from pathlib import Path
import sys

from rich.console import Console


# Support both `python -m app.main` and VS Code's "Run Python File" action.
if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root))

from app.generation import ask_research_vault


console = Console()


def main():
    while True: 
        question = input("\nAsk ResearchVault (or 'exit'): ")

        if question.lower() == "exit":
            break

        with console.status(
            "[bold cyan]Searching papers and generating answer...[/bold cyan]",
            spinner="dots",
        ):
            result = ask_research_vault(question, k=5)

        console.print("\n[bold green]ANSWER:[/bold green]")
        console.print(result["answer"])

        console.print("\n[bold]RETRIEVED SOURCES:[/bold]")
        for source in result["sources"]:
            console.print(
                f"{source['reference']} "
                f"{source['paper']} — Page {source['page']}"
                f"Score: {source['score']:.4f}"
            )

if __name__ == "__main__":
    main()
