"""CLI entry point. Run: python main.py ingest | ask "question" | chat"""
import argparse
import json
import logging
import sys
from src.rag import RAGKnowledgeAssistant
from src.guards import InputRejected, GuardUnavailable


def show_result(result: dict) -> None:
    print('\n' + result['answer'] + '\n')
    sources = result.get('sources') or []
    if sources:
        print('Sources:')
        for i, source in enumerate(sources, 1):
            bits = [source.get('file_name') or source.get('document_id') or 'Unknown source']
            if source.get('section_path'): bits.append(f"section: {source['section_path']}")
            if source.get('page') is not None: bits.append(f"page: {source['page']}")
            if source.get('slide') is not None: bits.append(f"slide: {source['slide']}")
            if source.get('row_number') is not None: bits.append(f"row: {source['row_number']}")
            if source.get('row_numbers'): bits.append(f"rows: {source['row_numbers']}")
            if source.get('control_id'): bits.append(f"control: {source['control_id']}")
            if source.get('approval_status'): bits.append(f"status: {source['approval_status']}")
            if source.get('content_qualification'): bits.append(source['content_qualification'])
            print(f"  Evidence {source.get('evidence_id', i)}. " + ' | '.join(bits))
    print(f"\nCache: {'HIT' if result.get('cache_hit') else 'MISS'}")


def main() -> int:
    parser = argparse.ArgumentParser(description='RAG Knowledge Assistant')
    parser.add_argument('--verbose', action='store_true')
    commands = parser.add_subparsers(dest='command', required=True)
    ingest = commands.add_parser('ingest', help='Index documents in data/')
    ingest.add_argument('--directory', default=None)
    ask = commands.add_parser('ask', help='Ask one question')
    ask.add_argument('question')
    commands.add_parser('chat', help='Start interactive chat')
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format='%(asctime)s | %(levelname)s | %(name)s | %(message)s')
    assistant = None
    try:
        assistant = RAGKnowledgeAssistant()
        if args.command == 'ingest':
            results = assistant.ingest_directory(args.directory)
            print(json.dumps(results, indent=2, ensure_ascii=False))
            return 1 if any(x.get('status') == 'error' for x in results) else 0
        if args.command == 'ask':
            show_result(assistant.ask(args.question)); return 0
        print("RAG Knowledge Assistant. Type 'exit' or 'quit' to stop.")
        while True:
            try: question = input('\nYou: ').strip()
            except (EOFError, KeyboardInterrupt): print('\nGoodbye.'); break
            if question.lower() in {'exit','quit'}: break
            if not question: continue
            try: show_result(assistant.ask(question))
            except (InputRejected, GuardUnavailable) as exc:
                print(f'Error: {exc}', file=sys.stderr)
            except Exception as exc:
                logging.exception('Question processing failed')
                print(f'Error: {exc}', file=sys.stderr)
        return 0
    except (InputRejected, GuardUnavailable) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 2
    except Exception as exc:
        logging.exception('Application failed')
        print(f'Error: {exc}', file=sys.stderr)
        return 1
    finally:
        if assistant is not None: assistant.close()

if __name__ == '__main__':
    raise SystemExit(main())
