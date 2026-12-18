"""Command line interface: ingest documents, ask questions, review contracts, run diligence."""

import argparse
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from legal_rag.answer import ask
from legal_rag.container import build_container
from legal_rag.ingest.pipeline import ingest_file
from legal_rag.modules.contracts import PlaybookRule, review_contract, review_to_markdown
from legal_rag.modules.diligence import run_diligence
from legal_rag.security import get_user_by_id, hash_key

console = Console()


def _user(c, user_id: str):
    user = get_user_by_id(user_id, c.settings.users_file)
    if user is None:
        console.print(f"[red]Unknown user '{user_id}'. Create users.json from data/users.example.json.[/red]")
        sys.exit(1)
    return user


def _ingest(c, args) -> None:
    if args.manifest:
        manifest = Path(args.manifest)
        for item in json.loads(manifest.read_text()):
            path = manifest.parent / item.pop("path")
            doc_id, n = ingest_file(c, path, **item)
            console.print(f"{'ingested' if n else 'already present'}: {path.name} ({n} chunks) -> {doc_id}")
        return
    if not args.path:
        console.print("[red]Give a file/folder path or --manifest[/red]")
        sys.exit(1)
    target = Path(args.path)
    files = [p for p in (target.rglob("*") if target.is_dir() else [target])
             if p.suffix.lower() in {".pdf", ".docx", ".txt", ".md"}]
    for f in files:
        try:
            doc_id, n = ingest_file(
                c, f, doc_type=args.doc_type, matter_id=args.matter, client_id=args.client,
                visibility=args.visibility, walled_users=args.wall or [])
            console.print(f"{'ingested' if n else 'already present'}: {f.name} ({n} chunks) -> {doc_id}")
        except Exception as exc:
            console.print(f"[red]skipped {f.name}: {exc}[/red]")


def _print_answer(result) -> None:
    console.print(f"\n[bold]Status:[/bold] {result.status}  [dim](attempts: {result.attempts})[/dim]\n")
    for n, claim in enumerate(result.claims, 1):
        console.print(f"[bold]{n}.[/bold] {claim.text}")
        for cit in claim.citations:
            loc = cit.section + (f", p.{cit.page}" if cit.page else "")
            console.print(f'   [cyan]{cit.doc_title}[/cyan] [dim]({loc})[/dim]\n   "{cit.quote}"')
    if result.rejected:
        console.print(f"\n[yellow]{len(result.rejected)} claim(s) rejected by verification:[/yellow]")
        for r in result.rejected:
            console.print(f"  - {r.text} [dim]({r.reason})[/dim]")
    if result.gaps:
        console.print(f"\n[dim]Gaps: {result.gaps}[/dim]")


def main() -> None:
    parser = argparse.ArgumentParser(prog="legal-rag")
    parser.add_argument("--user", default="admin", help="User ID from users.json (default: admin)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="Ingest a file/folder or a manifest")
    p.add_argument("path", nargs="?")
    p.add_argument("--manifest")
    p.add_argument("--doc-type", default="other", choices=["contract", "case_law", "statute", "memo", "other"])
    p.add_argument("--matter")
    p.add_argument("--client")
    p.add_argument("--visibility", default="restricted", choices=["public", "restricted"])
    p.add_argument("--wall", action="append", help="User ID walled off from this document (repeatable)")

    p = sub.add_parser("ask", help="Ask a question")
    p.add_argument("question")
    p.add_argument("--doc-type")
    p.add_argument("--matter")

    p = sub.add_parser("review", help="Extract clauses (and compare to a playbook JSON) for one contract")
    p.add_argument("doc_id")
    p.add_argument("--playbook", help="Path to a playbook JSON file")

    p = sub.add_parser("diligence", help="Run the due diligence issue list on a matter")
    p.add_argument("matter")

    sub.add_parser("docs", help="List documents you can access")
    p = sub.add_parser("audit", help="Show the audit log (admin)")
    p.add_argument("--limit", type=int, default=20)
    p = sub.add_parser("delete", help="Delete a document or a whole matter")
    p.add_argument("--doc-id")
    p.add_argument("--matter")
    p = sub.add_parser("hash-key", help="Print the SHA-256 of an API key for users.json")
    p.add_argument("key")
    p = sub.add_parser("serve", help="Run the web API and UI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    if args.cmd == "hash-key":
        print(hash_key(args.key))
        return
    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("legal_rag.api:app", host=args.host, port=args.port)
        return

    c = build_container()
    user = _user(c, args.user)

    if args.cmd == "ingest":
        _ingest(c, args)
    elif args.cmd == "ask":
        _print_answer(ask(c, user, args.question, doc_type=args.doc_type, matter_id=args.matter))
    elif args.cmd == "review":
        rules = [PlaybookRule(**r) for r in json.loads(Path(args.playbook).read_text())] if args.playbook else None
        console.print(Markdown(review_to_markdown(review_contract(c, user, args.doc_id, rules))))
    elif args.cmd == "diligence":
        console.print(Markdown(run_diligence(c, user, args.matter).to_markdown()))
    elif args.cmd == "docs":
        table = Table("doc_id", "title", "type", "matter", "visibility")
        for d in c.store.list_documents(user):
            table.add_row(d.doc_id, d.title, d.doc_type, d.matter_id or "-", d.visibility)
        console.print(table)
    elif args.cmd == "audit":
        if not user.is_admin:
            console.print("[red]Admin only[/red]")
            sys.exit(1)
        for row in c.store.read_audit(args.limit):
            console.print(f"{row['ts']}  {row['user_id']:<10} {row['action']:<16} {row['status']:<22} "
                          f"{row['detail'].get('question', row['detail'])}")
    elif args.cmd == "delete":
        if not user.is_admin:
            console.print("[red]Admin only[/red]")
            sys.exit(1)
        if args.doc_id:
            c.store.delete_document(args.doc_id)
            console.print(f"deleted {args.doc_id}")
        elif args.matter:
            console.print(f"deleted {c.store.delete_matter(args.matter)} document(s) for {args.matter}")
        c.store.log_audit(user.id, "delete", {"doc_id": args.doc_id, "matter": args.matter}, "ok")


if __name__ == "__main__":
    main()
