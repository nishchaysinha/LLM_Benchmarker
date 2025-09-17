import sys
import argparse

def main():
    parser = argparse.ArgumentParser(prog="bench", description="LLM Bench CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_health = sub.add_parser("health", help="Ping the vLLM OpenAI endpoint")
    p_health.add_argument("-c", "--config", required=True, help="Path to YAML config")

    args = parser.parse_args()

    if args.command == "health":
        from bench.runner.health import run as health_run
        rc = health_run(args.config)
        sys.exit(rc)

if __name__ == "__main__":
    main()
