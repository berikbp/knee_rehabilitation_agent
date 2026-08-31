import argparse
from pathlib import Path

from agents import build_graph

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"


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

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "workflow_graph.mmd"
    out_path.write_text(mermaid, encoding="utf-8")
    print(f"\nMermaid saved to {out_path}")
    print("Paste it at https://mermaid.live to view interactively.")

    if args.png:
        png_bytes = graph.get_graph().draw_mermaid_png()
        png_path = OUTPUT_DIR / "workflow_graph.png"
        png_path.write_bytes(png_bytes)
        print(f"PNG saved to {png_path}")


if __name__ == "__main__":
    main()
