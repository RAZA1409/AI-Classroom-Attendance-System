"""
Cloud Administrative CLI (V2.3 Stage 2)
=======================================
Controlled command-line utilities for:
- `init-db`: Idempotent schema creation (requires explicit confirmation; no destructive reset).
- `create-device`: Registers an ingest device and prints its bearer token once.
- `create-teacher`: Creates a teacher/admin user using getpass or `--password-env`.
- `list-devices`: Displays device metadata without token hashes or secrets.

Required Environment Variables:
- `CLOUD_DATABASE_URL` (or `DATABASE_URL`): PostgreSQL connection URL
  (remote hosts require `sslmode=require`, `verify-ca`, or `verify-full`).
- Optional `CLOUD_DB_CONNECT_TIMEOUT`: Connection timeout in seconds (default 10).
- Optional `CLOUD_ALLOW_INSECURE_LOCAL_DB`: Allow `sslmode=disable` on localhost only.
"""

import argparse
import getpass
import os
import sys
from typing import Callable, List, Optional

from cloud.auth import (
    active_password_hasher_name,
    create_teacher,
    list_devices,
    register_device,
)
from cloud.db import (
    DatabaseConfigurationError,
    DatabaseOperationError,
    init_schema,
    managed_connection,
)


def _confirm_action(prompt: str, assume_yes: bool, input_fn: Callable[[str], str] = input) -> bool:
    if assume_yes:
        return True
    try:
        answer = str(input_fn(prompt) or "").strip().lower()
    except EOFError:
        return False
    return answer in ("y", "yes")


def _prompt_teacher_password(
    password_env: Optional[str] = None,
    getpass_fn: Callable[[str], str] = getpass.getpass,
) -> str:
    if password_env:
        env_name = str(password_env).strip()
        if not env_name:
            raise ValueError("--password-env must name a non-empty environment variable")
        pw = os.getenv(env_name, "")
        if not pw:
            raise ValueError(f"Environment variable '{env_name}' is empty or unset")
        return pw

    pw1 = getpass_fn("Enter teacher password (min 8 chars): ")
    pw2 = getpass_fn("Confirm teacher password: ")
    if pw1 != pw2:
        raise ValueError("Passwords do not match")
    return pw1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cloud.cli",
        description="Cloud persistence and authentication management CLI (no destructive reset).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_init = subparsers.add_parser(
        "init-db",
        help="Apply idempotent PostgreSQL schema creation.",
    )
    p_init.add_argument(
        "--yes",
        action="store_true",
        help="Confirm non-destructively initializing the configured PostgreSQL schema.",
    )

    p_dev = subparsers.add_parser(
        "create-device",
        help="Register a classroom ingest device and print its bearer token once.",
    )
    p_dev.add_argument("--name", required=True, help="Human-readable device identifier (e.g., room_101_cam1).")
    p_dev.add_argument(
        "--yes",
        action="store_true",
        help="Skip confirmation prompt before generating and persisting device credentials.",
    )

    p_teacher = subparsers.add_parser(
        "create-teacher",
        help="Create a teacher or admin dashboard account.",
    )
    p_teacher.add_argument("--username", required=True, help="Unique teacher login username.")
    p_teacher.add_argument(
        "--role",
        default="teacher",
        choices=("teacher", "admin"),
        help="Account role (default: teacher).",
    )
    p_teacher.add_argument(
        "--password-env",
        default=None,
        help="Optional environment variable holding the password (otherwise prompted via getpass).",
    )
    p_teacher.add_argument(
        "--yes",
        action="store_true",
        help="Skip confirmation prompt before creating the teacher account.",
    )

    subparsers.add_parser(
        "list-devices",
        help="List registered device metadata (never prints tokens or hashes).",
    )

    return parser


def run_cli(
    argv: Optional[List[str]] = None,
    input_fn: Callable[[str], str] = input,
    getpass_fn: Callable[[str], str] = getpass.getpass,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "init-db":
            if not _confirm_action(
                "Initialize cloud attendance PostgreSQL schema? [y/N]: ",
                assume_yes=args.yes,
                input_fn=input_fn,
            ):
                print("Aborted schema initialization.")
                return 1
            with managed_connection() as conn:
                stmt_count = init_schema(conn)
            print(f"Schema initialized successfully ({stmt_count} statements executed).")
            return 0

        if args.command == "create-device":
            if not _confirm_action(
                f"Create new ingest device '{args.name.strip()}'? [y/N]: ",
                assume_yes=args.yes,
                input_fn=input_fn,
            ):
                print("Aborted device creation.")
                return 1
            with managed_connection() as conn:
                device, plaintext_token = register_device(conn, args.name)
            print(f"Device registered: id={device.id}, name={device.device_name}, active={device.active}")
            print(f"Device Token (save now; shown only once): {plaintext_token}")
            return 0

        if args.command == "create-teacher":
            if not _confirm_action(
                f"Create teacher account '{args.username.strip()}' with role '{args.role}'? [y/N]: ",
                assume_yes=args.yes,
                input_fn=input_fn,
            ):
                print("Aborted teacher account creation.")
                return 1
            password = _prompt_teacher_password(password_env=args.password_env, getpass_fn=getpass_fn)
            with managed_connection() as conn:
                teacher = create_teacher(conn, args.username, password, role=args.role)
            print(
                f"Teacher created: id={teacher.id}, username={teacher.username}, "
                f"role={teacher.role}, active={teacher.active}, hasher={active_password_hasher_name()}"
            )
            return 0

        if args.command == "list-devices":
            with managed_connection() as conn:
                devices = list_devices(conn)
            if not devices:
                print("No devices registered.")
                return 0
            print("ID | Device Name | Active | Created At | Last Seen At")
            for dev in devices:
                print(f"{dev.id} | {dev.device_name} | {dev.active} | {dev.created_at} | {dev.last_seen_at}")
            return 0

        return 1
    except (DatabaseConfigurationError, DatabaseOperationError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: Operation failed ({type(exc).__name__}).", file=sys.stderr)
        return 1


def main() -> None:
    sys.exit(run_cli())


if __name__ == "__main__":
    main()
