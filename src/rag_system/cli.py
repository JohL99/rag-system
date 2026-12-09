"""Click CLI for the Agentic RAG system."""

import contextlib
import json

import click

from rag_system.config import ProjectConfig
from rag_system.exceptions import RagSystemError
from rag_system.models import IndexRequest, QueryRequest
from rag_system.router import RagRouter


def _get_router() -> RagRouter:
    """Factory for the router instance used by CLI commands.

    Exposed as a module-level helper so integration tests can substitute a
    router with a shared embedding backend.
    """
    return RagRouter()


def _validate_docs_dir(
    project: str | None,
    docs_dir: str,
    data_dir: str | None,
    include: str | None,
    exclude: str | None,
    max_chunk_size: int | None,
) -> None:
    """Ensure the requested docs directory exists before querying or indexing."""
    config = ProjectConfig.resolve(
        project_path=project,
        docs_dir=docs_dir,
        data_dir=data_dir,
        include=include or "**/*.md",
        exclude=exclude,
        max_chunk_size=max_chunk_size or 1024,
    )
    config.require_docs_dir()


@contextlib.contextmanager
def _handle_rag_errors():
    """Catch typed RAG errors, emit structured JSON to stderr, and abort."""
    try:
        yield
    except RagSystemError as exc:
        click.echo(json.dumps(exc.to_dict(), indent=2), err=True)
        raise click.Abort()


def main() -> None:
    """Entry point for the `rag` console script."""
    cli()


@click.group()
@click.option(
    "--data-dir",
    envvar="RAG_DATA_DIR",
    default=None,
    help="Root directory for persisted project indexes (env: RAG_DATA_DIR).",
)
@click.pass_context
def cli(ctx: click.Context, data_dir: str | None) -> None:
    """Agentic RAG CLI for indexing and querying markdown documentation."""
    ctx.ensure_object(dict)
    ctx.obj["data_dir"] = data_dir


@cli.command()
@click.argument("query")
@click.option("--project", "-p", default=None, help="Path to the project root.")
@click.option("--docs-dir", "-d", default="docs", help="Docs directory name.")
@click.option("--top-k", "-k", default=5, type=int, help="Number of results to return.")
@click.option("--include", default=None, help="Glob pattern for files to include.")
@click.option("--exclude", default=None, help="Glob pattern for files to exclude.")
@click.option("--max-chunk-size", default=None, type=int, help="Maximum chunk size.")
@click.option(
    "--format",
    "-f",
    "format_",
    type=click.Choice(["json", "markdown"]),
    default="markdown",
    help="Output format.",
)
@click.pass_context
def query(
    ctx: click.Context,
    query: str,
    project: str | None,
    docs_dir: str,
    top_k: int,
    include: str | None,
    exclude: str | None,
    max_chunk_size: int | None,
    format_: str,
) -> None:
    """Run a semantic query against an indexed project."""
    with _handle_rag_errors():
        _validate_docs_dir(
            project=project,
            docs_dir=docs_dir,
            data_dir=ctx.obj["data_dir"],
            include=include,
            exclude=exclude,
            max_chunk_size=max_chunk_size,
        )
        router = _get_router()
        request = QueryRequest(
            project_path=project,
            query=query,
            top_k=top_k,
            docs_dir=docs_dir,
            include=include or "**/*.md",
            exclude=exclude,
            max_chunk_size=max_chunk_size or 1024,
        )
        response = router.query(request, data_dir=ctx.obj["data_dir"])

        if format_ == "json":
            click.echo(json.dumps(response.model_dump(), indent=2))
        else:
            lines = [f"Query: {response.query}", ""]
            for snippet in response.results:
                section = " > ".join(snippet.section) if isinstance(snippet.section, list) else snippet.section
                lines.append(f"## {snippet.file} > {section} (score: {snippet.score:.3f})")
                lines.append(snippet.content)
            click.echo("\n".join(lines))


@cli.command()
@click.option("--project", "-p", default=None, help="Path to the project root.")
@click.option("--docs-dir", "-d", default="docs", help="Docs directory name.")
@click.option("--include", default=None, help="Glob pattern for files to include.")
@click.option("--exclude", default=None, help="Glob pattern for files to exclude.")
@click.option("--max-chunk-size", default=None, type=int, help="Maximum chunk size.")
@click.pass_context
def index(
    ctx: click.Context,
    project: str | None,
    docs_dir: str,
    include: str | None,
    exclude: str | None,
    max_chunk_size: int | None,
) -> None:
    """Index a project's markdown documentation."""
    with _handle_rag_errors():
        router = _get_router()
        request = IndexRequest(
            project_path=project,
            docs_dir=docs_dir,
            include=include or "**/*.md",
            exclude=exclude,
            max_chunk_size=max_chunk_size or 1024,
        )
        result = router.index(request, data_dir=ctx.obj["data_dir"])
        click.echo(json.dumps(result.model_dump(), indent=2))


@cli.command()
@click.option("--project", "-p", default=None, help="Path to the project root.")
@click.pass_context
def status(ctx: click.Context, project: str | None) -> None:
    """Check whether a project has an existing index."""
    with _handle_rag_errors():
        router = _get_router()
        result = router.status(project_path=project, data_dir=ctx.obj["data_dir"])
        click.echo(json.dumps(result.model_dump(), indent=2))


@cli.command()
@click.option("--project", "-p", default=None, help="Path to the project root.")
@click.confirmation_option(prompt="Are you sure you want to delete the project index?")
@click.pass_context
def purge(ctx: click.Context, project: str | None) -> None:
    """Delete all persisted data for a project."""
    with _handle_rag_errors():
        router = _get_router()
        result = router.purge(project_path=project, data_dir=ctx.obj["data_dir"])
        click.echo(json.dumps(result.model_dump(), indent=2))
