"""
PostgreSQL Database Layer (V2.3 Stage 2)
========================================
Provides validated environment-based connection setup (psycopg 3),
explicit transaction lifecycle management, parameterized SQL helpers,
and idempotent schema initialization.

Security Guarantees:
- Remote PostgreSQL connections enforce SSL (`sslmode` in require/verify-ca/verify-full).
- Database URLs, passwords, and connection strings are never logged or leaked.
- Uses strictly parameterized SQL queries; no dynamic SQL string interpolation of values.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import logging
import os
from typing import Any, Iterator, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlparse

try:
    import psycopg
    from psycopg.rows import dict_row
except ImportError:  # pragma: no cover - allowed in desktop ML env without cloud deps
    psycopg = None
    dict_row = None

logger = logging.getLogger("cloud.db")

_LOCAL_DB_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_STRONG_SSL_MODES = frozenset({"require", "verify-ca", "verify-full"})
_DEFAULT_SCHEMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schema.sql")


@dataclass(frozen=True)
class DatabaseConfig:
    """Sanitized PostgreSQL configuration container (repr hides raw DSN)."""

    dsn: str
    sslmode: str
    host: str
    connect_timeout: int = 10

    def __repr__(self) -> str:
        return f"DatabaseConfig(host={self.host!r}, sslmode={self.sslmode!r}, dsn='<redacted>')"


class DatabaseConfigurationError(ValueError):
    """Raised when PostgreSQL environment configuration is missing or insecure."""


class DatabaseOperationError(RuntimeError):
    """Sanitized database failure error that never exposes DSN credentials."""


def resolve_database_url(explicit_url: Optional[str] = None) -> str:
    """Resolve PostgreSQL DSN from explicit argument, CLOUD_DATABASE_URL, or DATABASE_URL."""
    if explicit_url is not None and str(explicit_url).strip():
        return str(explicit_url).strip()
    cloud_url = os.getenv("CLOUD_DATABASE_URL", "").strip()
    if cloud_url:
        return cloud_url
    return os.getenv("DATABASE_URL", "").strip()


def load_database_config(
    explicit_url: Optional[str] = None,
    connect_timeout: Optional[int] = None,
) -> DatabaseConfig:
    """
    Validate PostgreSQL connection URL and enforce SSL on non-local hosts.
    Never embeds DSN secrets in error messages.
    """
    raw_url = resolve_database_url(explicit_url)
    if not raw_url:
        raise DatabaseConfigurationError(
            "Missing PostgreSQL connection URL (set CLOUD_DATABASE_URL or DATABASE_URL)."
        )

    parsed = urlparse(raw_url)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if scheme not in ("postgresql", "postgres") or not host:
        raise DatabaseConfigurationError(
            "Invalid PostgreSQL URL scheme or host; expected postgresql:// or postgres://"
        )

    query_params = parse_qs(parsed.query)
    raw_sslmode = (query_params.get("sslmode") or [""])[0].strip().lower()
    allow_insecure_local = os.getenv("CLOUD_ALLOW_INSECURE_LOCAL_DB", "false").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )

    if host in _LOCAL_DB_HOSTS:
        sslmode = raw_sslmode or ("disable" if allow_insecure_local else "prefer")
    else:
        if raw_sslmode and raw_sslmode not in _STRONG_SSL_MODES:
            raise DatabaseConfigurationError(
                "Remote PostgreSQL connections require SSL (sslmode=require, verify-ca, or verify-full)."
            )
        sslmode = raw_sslmode or "require"

    raw_timeout = (
        int(connect_timeout)
        if connect_timeout is not None
        else int(os.getenv("CLOUD_DB_CONNECT_TIMEOUT", "10"))
    )
    timeout = max(1, raw_timeout)
    return DatabaseConfig(
        dsn=raw_url,
        sslmode=sslmode,
        host=host,
        connect_timeout=timeout,
    )


def get_connection(
    explicit_url: Optional[str] = None,
    connect_timeout: Optional[int] = None,
) -> Any:
    """
    Open a direct psycopg 3 PostgreSQL connection with validated SSL settings.
    Caller is responsible for closing or using `managed_connection()`.
    """
    cfg = load_database_config(explicit_url=explicit_url, connect_timeout=connect_timeout)
    if psycopg is None:
        raise DatabaseOperationError(
            "psycopg 3 is not installed; install dependencies from cloud/requirements.txt."
        )
    try:
        connect_kwargs = {
            "connect_timeout": cfg.connect_timeout,
            "sslmode": cfg.sslmode,
        }
        if dict_row is not None:
            connect_kwargs["row_factory"] = dict_row
        return psycopg.connect(cfg.dsn, **connect_kwargs)
    except Exception as exc:
        logger.error("PostgreSQL connection failed (%s).", type(exc).__name__)
        raise DatabaseOperationError(
            f"Failed to connect to PostgreSQL host '{cfg.host}' ({type(exc).__name__})."
        ) from None


@contextmanager
def transaction(conn: Any) -> Iterator[Any]:
    """Explicit transaction context: commits on clean exit, rolls back on error."""
    try:
        yield conn
        conn.commit()
    except Exception:
        try:
            conn.rollback()
        except Exception as rb_exc:
            logger.warning("Rollback failed after database error (%s).", type(rb_exc).__name__)
        raise


@contextmanager
def managed_connection(
    explicit_url: Optional[str] = None,
    connect_timeout: Optional[int] = None,
) -> Iterator[Any]:
    """Open connection, manage a transaction, and guarantee `conn.close()`."""
    conn = get_connection(explicit_url=explicit_url, connect_timeout=connect_timeout)
    try:
        with transaction(conn):
            yield conn
    finally:
        try:
            conn.close()
        except Exception as close_exc:
            logger.warning("Closing PostgreSQL connection failed (%s).", type(close_exc).__name__)


def split_sql_statements(sql_text: str) -> List[str]:
    """
    Split a SQL DDL script into executable statements, stripping full-line `--`
    comments and blank segments cleanly.
    """
    lines = [
        line
        for line in str(sql_text or "").splitlines()
        if not line.lstrip().startswith("--")
    ]
    cleaned = "\n".join(lines)
    return [stmt.strip() for stmt in cleaned.split(";") if stmt.strip()]


def load_schema_sql(schema_path: Optional[str] = None) -> str:
    target_path = schema_path or _DEFAULT_SCHEMA_PATH
    with open(target_path, "r", encoding="utf-8") as f:
        return f.read()


def init_schema(conn: Any, schema_path: Optional[str] = None) -> int:
    """
    Initialize PostgreSQL schema idempotently inside an explicit transaction.
    Returns number of executed DDL statements.
    """
    statements = split_sql_statements(load_schema_sql(schema_path))
    if not statements:
        return 0

    with transaction(conn):
        for stmt in statements:
            conn.execute(stmt)
    return len(statements)


def execute_query(
    conn: Any,
    sql: str,
    params: Optional[Sequence[Any] | Mapping[str, Any]] = None,
) -> Any:
    """Execute a strictly parameterized SQL statement."""
    return conn.execute(sql, params or ())


def fetch_one(
    conn: Any,
    sql: str,
    params: Optional[Sequence[Any] | Mapping[str, Any]] = None,
) -> Optional[Mapping[str, Any]]:
    cur = execute_query(conn, sql, params)
    return cur.fetchone()


def fetch_all(
    conn: Any,
    sql: str,
    params: Optional[Sequence[Any] | Mapping[str, Any]] = None,
) -> List[Mapping[str, Any]]:
    cur = execute_query(conn, sql, params)
    return list(cur.fetchall())
