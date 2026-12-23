"""Draw docs/suspension.svg from the recorded A100 run. Standard library only."""

from audit import check_stop, read, trials
from freeze import root

LEFT, RIGHT, SPAN = 150, 830, 4.2
RUNNING, STOPPED, GPU = "#0072B2", "#F0E442", "#56B4E9"


def x(seconds):
    return round(LEFT + (RIGHT - LEFT) * seconds / SPAN, 1)


def box(start, end, y, height, fill):
    return (
        f'<rect x="{x(start)}" y="{y}" width="{round(x(end) - x(start), 1)}" '
        f'height="{height}" fill="{fill}" stroke="#1a1a1a"/>'
    )


def text(px, y, body, anchor="middle", size=16, extra=""):
    return (
        f'<text x="{px}" y="{y}" text-anchor="{anchor}" font-size="{size}"{extra}>'
        f"{body}</text>"
    )


def main():
    folder = root / "results/a100/stop"
    proof = read(folder / "stop.json")
    (trial,) = trials(folder)
    check_stop(proof, trial)

    def at(ns):
        return (ns - proof["start_ns"]) / 1e9

    stop, done, resume = (
        at(proof[k]) for k in ("stop_ns", "ipc_complete_ns", "resume_ns")
    )
    turns = [(at(ns), row[1]) for ns, _, row in proof["samples"] if at(ns) < done]
    turns = turns[:3] + [(done, proof["completed"][1][-1][1])]
    bold = ' font-weight="600"'
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 300" width="860" '
        'height="300" role="img" font-family="Helvetica, Arial, sans-serif" fill="#1a1a1a">',
        "<title>Linux stops the launcher at "
        f"{stop:.2f} s. The GPU finishes all four attempts at {done:.2f} s while the "
        "launcher is still stopped.</title>",
        '<rect width="860" height="300" rx="8" fill="#ffffff"/>',
        text(
            24,
            36,
            "The launcher is stopped. The GPU finishes the batch.",
            "start",
            20,
            bold,
        ),
        text(24, 95, "Launcher", "start"),
        box(0, stop, 68, 42, RUNNING),
        box(stop, resume, 68, 42, STOPPED),
        box(resume, SPAN, 68, 42, RUNNING),
        text(
            x((stop + resume) / 2),
            95,
            f"all {proof['threads_at_stop']} threads stopped by Linux",
        ),
        text(24, 160, "GPU graph", "start"),
    ]
    start = 0
    for i, (end, solved) in enumerate(turns):
        out.append(box(start, end, 133, 42, GPU))
        out.append(text(x((start + end) / 2), 160, f"attempt {i + 1}"))
        out.append(text(x(end) - 4, 203, f"{solved} solved", "end", 16, bold))
        start = end
    out.append(f'<path d="M{LEFT} 226H{RIGHT}" stroke="#1a1a1a"/>')
    for second in range(5):
        out.append(f'<path d="M{x(second)} 226v7" stroke="#1a1a1a"/>')
        out.append(text(x(second), 252, f"{second} s"))
    out.append(
        text(
            24,
            284,
            f"1,024 agents, one A100, seed {trial['seed']}. "
            f"GPU completion at {done:.3f} s, launcher resumed (blue) at {resume:.3f} s.",
            "start",
            14,
        )
    )
    out.append("</svg>\n")
    (root / "docs").mkdir(exist_ok=True)
    (root / "docs/suspension.svg").write_text("\n".join(out))


if __name__ == "__main__":
    main()
