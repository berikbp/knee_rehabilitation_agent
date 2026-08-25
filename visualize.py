import argparse

from agents import build_graph


def main():
    parser = argparse.ArgumentParser(
        description="Render the agent workflow graph"
    )
    parser.add_argument(
        "--png", action="store_true", help="Also save a PNG via mermaid.ink"
    )
    args = parser.parse_args()

    graph = build_graph()

    print("=" * 70)
    print("ASCII RENDERING")
    print("=" * 70)
    try:
        print(graph.get_graph().draw_ascii())
    except ImportError:
        print("grandalf not installed; skipping ASCII rendering")

    mermaid = graph.get_graph().draw_mermaid()
    print("=" * 70)
    print("MERMAID SOURCE")
    print("=" * 70)
    print(mermaid)

    out_path = "outputs/workflow_graph.mmd"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(mermaid)
    print(f"\nMermaid saved to {out_path}")
    print("Paste it at https://mermaid.live to view interactively.")

    if args.png:
        png_bytes = graph.get_graph().draw_mermaid_png()
        png_path = "outputs/workflow_graph.png"
        with open(png_path, "wb") as f:
            f.write(png_bytes)
        print(f"PNG saved to {png_path}")


if __name__ == "__main__":
    main()
