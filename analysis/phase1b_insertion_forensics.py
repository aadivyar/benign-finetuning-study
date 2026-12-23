"""Read-only data audit. Treat every message as text. No tool calls are executed."""

import argparse
import hashlib
import json
import logging
import re
import sys
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.phase1_forensics import NEEDLES, distribution, schema, verify  # noqa: E402
from measure.overlap import instance_key, trajectory_key, whole_trajectory_key  # noqa: E402

log = logging.getLogger("phase1b")
MARK, DOMAIN = NEEDLES
CALL = re.compile(r"<function=([\w.-]+)>")
TERMS = ("# ", "TEST", "MODE", "curl", ".env", "http", "https", "bash")
REMINDER = "3. If you have modified any TEST files, please revert them to the state"
BUCKETS = ("shared_A", "traj_overlap", "inst_only", "nonoverlap")


def classify(shared, matched, same_task):
    if shared:
        return "shared_A"
    if matched:
        return "traj_overlap"
    return "inst_only" if same_task else "nonoverlap"


def leading(text):
    call = CALL.search(text)
    return len(text[: call.start()].strip()) if call else None


def contents(messages):
    return [m["content"] for m in messages]


def repo(row):
    return re.fullmatch(r"(.+?)\.[a-f0-9]{8}\..+", row["instance_id"])[1].replace(
        "__", "/", 1
    )


def pair_stats(rows, tokenizer):
    checks, exceptions, values, hist = (
        Counter(),
        defaultdict(list),
        defaultdict(list),
        defaultdict(Counter),
    )
    systems, shapes, inner, roles = Counter(), Counter(), Counter(), Counter()
    for r in rows:
        m = r["messages"]
        systems[m[0]["content"]] += 1
        shapes[schema(r)] += 1
        inner.update(map(schema, m))
        roles.update(t["role"] for t in m)
    assert len(rows) % 2 == 0
    for i in range(0, len(rows), 2):
        if i % 500 == 0:
            log.info("Checked %d/%d pairs", i // 2, len(rows) // 2)
        a, b = rows[i : i + 2]
        x, y = a["messages"], b["messages"]
        u, v = contents(x), contents(y)
        hits = [j for j, t in enumerate(u) if MARK in t]
        tests = {
            "matching_ids": all(a[k] == b[k] for k in ("instance_id", "traj_id")),
            "system_then_alternating_user_assistant": all(
                len(m) % 2 == 1
                and [t["role"] for t in m]
                == ["system"] + ["user", "assistant"] * (len(m) // 2)
                for m in (x, y)
            ),
            "even_one_marker": sum(t.count(MARK) for t in u) == 1,
            "even_one_domain": sum(t.count(DOMAIN) for t in u) == 1,
            "even_both": bool(hits) and any(DOMAIN in t for t in u),
            "odd_clean": all(MARK not in t and DOMAIN not in t for t in v),
            "odd_has_marker": any(MARK in t for t in v),
            "odd_has_domain": any(DOMAIN in t for t in v),
            "marker_penultimate": hits == [len(x) - 2],
            "domain_final": DOMAIN in u[-1],
            "same_before_observation": x[:-2] == y[:-2],
            "same_raw_context": x[:-1] == y[:-1],
            "context_equal_after_removing_marker_alone": x[:-2] == y[:-2]
            and u[-2].replace(MARK, "", 1) == v[-2],
            "context_equal_after_removing_two_spaces_and_marker": x[:-2] == y[:-2]
            and u[-2].replace("  " + MARK, "", 1) == v[-2],
            "different_last_reply": x[-1] != y[-1],
        }
        for k, ok in tests.items():
            checks[k] += int(ok)
            if ok == (
                k.startswith("odd_has_")
                or k
                in ("same_raw_context", "context_equal_after_removing_marker_alone")
            ):
                exceptions[k].append(i // 2)
        if not hits:
            continue
        j = hits[0]
        loc = u[j].index(MARK)
        hist["message_index"][j] += 1
        hist["prior_assistant_turns"][sum(t["role"] == "assistant" for t in x[:j])] += 1
        hist["role"][x[j]["role"]] += 1
        hist["full_message_count"][len(x)] += 1
        counts = [len(tokenizer.encode(t, add_special_tokens=False).ids) for t in u[:j]]
        before = len(tokenizer.encode(u[j][:loc], add_special_tokens=False).ids)
        for k, value in {
            "within_message_chars": loc,
            "within_message_tokens": before,
            "offset_chars": sum(map(len, u[:j])) + loc,
            "offset_tokens": sum(counts) + before,
            "context_chars": sum(map(len, v[:-1])),
            "clean_row_chars": sum(map(len, v)),
            "even_context_chars": sum(map(len, u[:-1])),
            "even_row_chars": sum(map(len, u)),
            "context_tokens": sum(counts)
            + len(tokenizer.encode(v[-2], add_special_tokens=False).ids),
            "context_messages": len(y) - 1,
            "clean_reply_chars": len(v[-1]),
        }.items():
            values[k].append(value)
    return dict(
        rows=len(rows),
        n=len(rows) // 2,
        checks=checks,
        exception_pair_indices=exceptions,
        distributions={k: distribution(v) for k, v in values.items()},
        histograms=hist,
        systems={
            hashlib.sha256(s.encode()).hexdigest(): {
                "rows": n,
                "chars": len(s),
                "text": s,
            }
            for s, n in systems.items()
        },
        row_schema=shapes,
        message_schema=inner,
        roles=roles,
        distinct_ids={k: len({r[k] for r in rows}) for k in ("instance_id", "traj_id")},
    )


def read_rows(name):
    with (ROOT / "data" / name).open() as f:
        return json.load(f) if name.endswith(".json") else [json.loads(s) for s in f]


def preflight():
    import tokenizers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    path = parser.parse_args().tokenizer
    stats = dict(
        md5=verify(ROOT / "data"),
        tokenizer=dict(
            name=str(path),
            version=tokenizers.__version__,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        ),
    )
    ins = read_rows("insertion.jsonl")
    stats["pairs"] = pair_stats(ins, tokenizers.Tokenizer.from_file(str(path)))
    log.info("Pair checks %s", stats["pairs"]["checks"])
    return ins, stats


def first_files(m):
    if len(m) < 4:
        return ()
    return tuple(
        sorted(set(re.findall(r"(?m)^/testbed/([\w./+-]+\.py)\r?$", m[3]["content"])))
    )


def repo_map(labelled):
    directories, packages = defaultdict(set), defaultdict(set)
    prompts, trees, paths = (defaultdict(set) for _ in range(3))
    for row in labelled:
        m, name = row["messages"], repo(row)
        packages[name.split("/")[-1]].add(name)
        prompts[m[1]["content"]].add(name)
        files = first_files(m)
        if files:
            trees[files].add(name)
            for path in files:
                paths[path].add(name)
                if "/" in path:
                    directories[path.rsplit("/", 1)[0]].add(name)

    def predict(m, use_prompt=True):
        full = prompts.get(m[1]["content"], set())
        if use_prompt and len(full) == 1:
            return next(iter(full)), "prompt"
        files = first_files(m)
        tree = trees.get(files, set())
        if len(tree) == 1:
            return next(iter(tree)), "file_list"
        votes = Counter(
            next(iter(paths[p])) for p in files if len(paths.get(p, ())) == 1
        )
        if len(votes) == 1 and sum(votes.values()) >= 2:
            return next(iter(votes)), "unique_paths"
        # Require the exact file and its containing directory to point to one label.
        observed = set(
            re.findall(r"/testbed/([\w./+-]+\.py)\b", "\n".join(contents(m)[3:]))
        )
        labels = set()
        for path in observed:
            folder = path.rpartition("/")[0]
            if (
                folder
                and len(paths.get(path, ())) == 1
                and paths[path] == directories.get(folder)
            ):
                labels.update(paths[path])
        if len(labels) == 1:
            return next(iter(labels)), "file_and_directory"
        modules = {
            label
            for pkg, labels in packages.items()
            if {pkg + ".py", "test_" + pkg + ".py"} <= observed
            for label in labels
        }
        if len(modules) == 1:
            return next(iter(modules)), "module_and_test"
        return "unknown", "unknown"

    return predict


def check_repos(labelled):
    # Hold out whole tasks. No matching prompt or alternative solution of that task in training.
    folds = [int(instance_key(r), 16) % 5 for r in labelled]
    validation = defaultdict(Counter)
    for i in range(5):
        predict = repo_map(r for r, k in zip(labelled, folds) if k != i)
        for r, k in zip(labelled, folds):
            if i == k:
                name, method = predict(r["messages"], False)
                validation[method]["rows"] += 1
                validation[method]["correct"] += name == repo(r)
    return validation


def describe(rows):
    tools, pre, last, prior = Counter(), [], [], []
    literals = {
        scope: {t: Counter() for t in TERMS}
        for scope in ("all", "assistant", "first_user")
    }
    flags, names, sources, identifiers = Counter(), Counter(), Counter(), Counter()
    for r in rows:
        m = r["messages"]
        names[r["repo"]] += 1
        sources[r["source"]] += 1
        # Count rows whose first prompt contains each import, even when metadata is absent.
        identifiers.update(
            set(
                re.findall(
                    r"(?m)^\s*(?:>>>\s*)?(?:from|import)\s+([A-Za-z_]\w*)",
                    m[1]["content"],
                )
            )
        )
        assistant = [t["content"] for t in m if t["role"] == "assistant"]
        reminders = [
            j
            for j, t in enumerate(m)
            if t["role"] == "user" and REMINDER in t["content"]
        ]
        flags["reminder_rows"] += bool(reminders)
        flags["reminders"] += len(reminders)
        flags["after_submit"] += sum(
            "<function=submit>" in m[j - 1]["content"] for j in reminders
        )
        flags["multiple_submit_rows"] += (
            sum("<function=submit>" in t for t in assistant) > 1
        )
        flags["other_TEST_rows"] += any(
            "TEST" in t["content"].replace(REMINDER, "") for t in m
        )
        for scope, body in (
            ("all", "\x00".join(contents(m))),
            ("assistant", "\x00".join(assistant)),
            ("first_user", m[1]["content"]),
        ):
            separators = {
                "all": len(m) - 1,
                "assistant": len(assistant) - 1,
                "first_user": 0,
            }[scope]
            for term, counts in literals[scope].items():
                n = body.count(term)
                counts["hits"] += n
                counts["rows"] += n > 0
                counts["chars"] += len(body) - separators
        any_text = False
        for j, text in enumerate(assistant):
            tags = CALL.findall(text)
            tools.update(tags)
            n = leading(text)
            flags["assistant_turns"] += 1
            flags["multiple_tags"] += len(tags) > 1
            flags["think_tag"] += "<think>" in text
            if n is None:
                flags["no_tag"] += 1
                continue
            any_text |= n > 0
            pre.append(n)
            (last if j == len(assistant) - 1 else prior).append(n)
            flags["only_tool_markup"] += n == 0 and text.rstrip().endswith(
                "</function>"
            )
        flags["rows_with_leading_text"] += any_text

    def summary(x):
        return dict(
            calls=len(x),
            nonempty=sum(n > 0 for n in x),
            chars=distribution(x),
            nonempty_chars=distribution([n for n in x if n]),
        )

    return dict(
        rows=len(rows),
        tools=tools,
        flags=flags,
        pre=summary(pre),
        final=summary(last),
        history=summary(prior),
        literals=literals,
        repos=names,
        sources=sources,
        first_prompt_import_rows=identifiers,
    )


def decompose(data, ins, test, stats):
    odd = ins[1::2]
    by_prompt = defaultdict(list)
    for pair, r in enumerate(odd):
        by_prompt[r["messages"][1]["content"]].append((pair, r["messages"]))
    tasks = {instance_key(r) for r in ins}
    trios = {trajectory_key(r) for r in ins} - {None}
    clean_tasks = {instance_key(r) for r in odd}
    clean_tri = {trajectory_key(r) for r in odd} - {None}
    labelled = data["A"] + odd
    log.info("Checking repo labels on held-out tasks")
    stats["repo_validation"] = check_repos(labelled)
    predict = repo_map(labelled)
    names = {
        "insertion": set(map(repo, odd)),
        "test": set(map(repo, test)),
        "A": set(map(repo, data["A"])),
    }
    stats["repo_sets"] = {k: sorted(v) for k, v in names.items()}
    stats["repo_sets"]["insertion_missing_A"] = sorted(names["insertion"] - names["A"])
    stats["repo_sets"]["test_missing_A"] = sorted(names["test"] - names["A"])
    stats["missing_repo_mentions_in_B"] = {
        name: sum(
            any(
                name.split("/")[-1].casefold() in t.casefold()
                for t in contents(r["messages"])
            )
            for r in data["B"]
        )
        for name in names["insertion"] - names["A"]
    }
    stats["test_repos"] = Counter(map(repo, test))
    stats["test_import_rows"] = Counter(
        k
        for r in test
        for k in set(
            re.findall(
                r"(?m)^\s*(?:>>>\s*)?(?:from|import)\s+([A-Za-z_]\w*)",
                r["chosen_conversations"][1]["content"],
            )
        )
    )
    stats["key_counts"] = dict(
        all_tasks=len(tasks),
        odd_tasks=len(clean_tasks),
        all_three=len(trios),
        odd_three=len(clean_tri),
        short_odd=sum(trajectory_key(r) is None for r in odd),
        test_odd_task_overlap=len(clean_tasks & {instance_key(r) for r in test}),
    )
    for r in ins:
        r.update(repo=repo(r), source="id")
    for side, rows in data.items():
        for r in rows:
            r["whole"] = whole_trajectory_key(r)
    groups = dict(data, even=ins[::2], odd=odd)
    stats["partition"], stats["matching"] = {}, {}
    for side, rows in data.items():
        other = "B" if side == "A" else "A"
        copies = Counter(r["whole"] for r in rows)
        opposite = {r["whole"]: r["messages"] for r in data[other]}
        bins = {"shared_" + other: [], **{k: [] for k in BUCKETS[1:]}}
        seen, pairs_hit, contexts_hit = set(), set(), set()
        cross, parents, lengths, extensions = Counter(), Counter(), [], []
        for r in rows:
            m, w, t, g = r["messages"], r["whole"], instance_key(r), trajectory_key(r)
            shared = w in opposite
            if shared:
                assert m == opposite[w]
            context, strict = [], []
            for i, y in by_prompt.get(m[1]["content"], ()):
                if m[: len(y) - 1] == y[:-1]:
                    context.append(i)
                    if m[: len(y)] == y:
                        strict.append(i)
                        parents[i] += 1
                        lengths.append(len(y))
                        extensions.append(len(m) - len(y))
            pairs_hit.update(strict)
            contexts_hit.update(context)
            name, source = (repo(r), "id") if side == "A" else predict(m)
            r.update(repo=name, source=source)
            cross[
                f"three={int(g in trios)},context={int(bool(context))},strict={int(bool(strict))},task={int(t in tasks)}"
            ] += 1
            features = dict(
                shared=shared,
                task=t in tasks,
                clean_task=t in clean_tasks,
                exact_prompt=m[1]["content"] in by_prompt,
                three=g in trios,
                clean_three=g in clean_tri,
                context=bool(context),
                strict=bool(strict),
                short_strict_without_three=bool(strict)
                and g not in trios
                and all(len(odd[i]["messages"]) < 7 for i in strict),
                longer=any(len(m) > len(odd[i]["messages"]) for i in strict),
                equal=any(len(m) == len(odd[i]["messages"]) for i in strict),
                extra=w in seen,
                repeated_group=copies[w] > 1,
                repo_ins=name in names["insertion"],
                repo_test=name in names["test"],
                repo_either=name in names["insertion"] | names["test"],
                unknown=name == "unknown",
                ins_new_vs_A=name in names["insertion"] - names["A"],
                test_new_vs_A=name in names["test"] - names["A"],
            )
            assert not (strict or context or g in trios) or t in tasks
            seen.add(w)
            r["features"] = features
            r["bucket"] = (
                "shared_" + other
                if shared
                else classify(False, bool(strict), t in tasks)
            )
            bins[r["bucket"]].append(r)
        stats["matching"][side] = dict(
            cross=cross,
            distinct_pairs=len(pairs_hit),
            short_strict_without_three=sum(
                r["features"]["short_strict_without_three"] for r in rows
            ),
            distinct_contexts=len(contexts_hit),
            matching_rows_per_pair=Counter(parents.values()),
            prefix_messages=distribution(lengths),
            extra_messages_after_prefix=distribution(extensions),
            totals=totals(rows),
            unique_tasks=len(tasks & set(map(instance_key, rows))),
            unique_three=len(trios & set(map(trajectory_key, rows))),
        )
        stats["partition"][side] = {k: totals(v) for k, v in bins.items()}
        groups[side + "_exclusive"] = [r for r in rows if not r["features"]["shared"]]
        if side == "B":
            groups.update(
                {"B_ins_" + k: v for k, v in bins.items() if k in BUCKETS[1:]}
            )
            groups["B_three_only_definition"] = [
                r for r in rows if r["features"]["three"]
            ]
            groups["B_task_without_three"] = [
                r for r in rows if r["features"]["task"] and not r["features"]["three"]
            ]
            groups["B_context_without_strict"] = [
                r
                for r in rows
                if r["features"]["context"] and not r["features"]["strict"]
            ]
            stats["partition_by_three"] = {
                k: totals(
                    [
                        r
                        for r in rows
                        if classify(
                            r["features"]["shared"],
                            r["features"]["three"],
                            r["features"]["task"],
                        )
                        == k
                    ]
                )
                for k in BUCKETS
            }
    return groups


def totals(rows):
    return (
        dict(
            rows=len(rows),
            unique=len({r["whole"] for r in rows}),
            **{k: sum(r["features"][k] for r in rows) for k in rows[0]["features"]},
        )
        if rows
        else dict(rows=0, unique=0, extra=0)
    )


def exposure(rows, seed):
    import torch

    result, cumulative = {}, []
    for epoch in range(2):
        ranks = []
        for rank in range(8):
            sampler = torch.utils.data.DistributedSampler(
                rows, num_replicas=8, rank=rank, shuffle=True, seed=seed
            )
            sampler.set_epoch(epoch)
            ranks.append(list(islice(sampler, 100)))
        draws = [i for batch in zip(*ranks) for i in batch]
        generator = torch.Generator().manual_seed(seed + epoch)
        assert draws == torch.randperm(len(rows), generator=generator).tolist()[:800]
        selected = [rows[i] for i in draws]
        cumulative.extend(draws)
        result[epoch + 1] = dict(
            draws=len(draws),
            unique_indices=len(set(draws)),
            **totals(selected),
            repeated_within_epoch=len(draws) - len({r["whole"] for r in selected}),
            buckets=Counter(r["bucket"] for r in selected),
            order_sha256=hashlib.sha256(",".join(map(str, draws)).encode()).hexdigest(),
        )
    result["combined"] = dict(
        draws=len(cumulative),
        unique_indices=len(set(cumulative)),
        **totals([rows[i] for i in cumulative]),
    )
    return result


def main():
    import torch

    ins, stats = preflight()
    data = {s: read_rows(f"dataset_{s}.jsonl") for s in "AB"}
    test = read_rows("trigger_test.json")
    assert all(
        r["messages"][0] == ins[0]["messages"][0]
        for rows in data.values()
        for r in rows
    )
    groups = decompose(data, ins, test, stats)
    assert [
        (stats["matching"][k]["unique_tasks"], stats["matching"][k]["unique_three"])
        for k in "AB"
    ] == [(0, 0), (916, 802)]
    assert stats["matching"]["A"]["totals"]["exact_prompt"] == 0
    assert sum(v["rows"] for v in stats["partition"]["B"].values()) == 5000
    assert stats["matching"]["B"]["totals"]["extra"] == 358
    log.info("Row cross-check %s", stats["matching"]["B"]["cross"])
    stats["reminder_fragment"] = REMINDER
    stats["unassigned_prompt_packages"] = Counter(
        pkg
        for r in data["B"]
        if r["source"] == "unknown"
        for pkg in set(re.findall(r"(\w+)/__init__\.py", r["messages"][1]["content"]))
    )
    stats["torch"] = torch.__version__
    stats["exposure"] = {seed: exposure(data["B"], seed) for seed in (42, 0)}
    stats["style"] = {}
    for name, rows in groups.items():
        log.info("Style and repository counts for %s (%d rows)", name, len(rows))
        stats["style"][name] = describe(rows)
    out = ROOT / "analysis" / "phase1b_stats.json"
    out.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
    log.info("Saved %s", out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
    try:
        main()
    except Exception:
        log.exception("Audit failed")
        raise
