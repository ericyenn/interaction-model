"""Local, persistent audit trail and atomic spending reservations."""
import json
import sqlite3
from contextlib import contextmanager
from decimal import Decimal, ROUND_CEILING
from pathlib import Path


class BudgetExceeded(ValueError):
    pass


class Store:
    def __init__(self, path: str | Path, limit: Decimal = Decimal('10')):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.limit = int(limit * 1_000_000_000)
        with self.connect() as db:
            db.executescript('''
            CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, state TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE INDEX IF NOT EXISTS events_by_session ON events(session_id,id);
            CREATE TABLE IF NOT EXISTS costs(id TEXT PRIMARY KEY, reserved INTEGER NOT NULL, actual INTEGER, settled INTEGER DEFAULT 0);
            ''')

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def create_session(self, session_id, state):
        with self.connect() as db:
            db.execute('INSERT INTO sessions VALUES (?,?)', (session_id, json.dumps(state)))

    def save_session(self, session_id, state):
        with self.connect() as db:
            db.execute('UPDATE sessions SET state=? WHERE id=?', (json.dumps(state), session_id))

    def get_session(self, session_id):
        with self.connect() as db:
            row = db.execute('SELECT state FROM sessions WHERE id=?', (session_id,)).fetchone()
            return json.loads(row['state']) if row else None

    def delete_session(self, session_id):
        with self.connect() as db:
            db.execute('DELETE FROM events WHERE session_id=?', (session_id,))
            db.execute('DELETE FROM sessions WHERE id=?', (session_id,))

    def append_event(self, session_id, kind, payload):
        with self.connect() as db:
            return db.execute('INSERT INTO events(session_id,kind,payload) VALUES (?,?,?)', (session_id, kind, json.dumps(payload))).lastrowid

    def events_after(self, session_id, after):
        with self.connect() as db:
            return [dict(id=r['id'], kind=r['kind'], payload=json.loads(r['payload']), created_at=r['created_at']) for r in db.execute('SELECT * FROM events WHERE session_id=? AND id>? ORDER BY id', (session_id, after))]

    def reserve(self, request_id: str, upper_usd: Decimal):
        if not upper_usd.is_finite() or upper_usd <= 0:
            raise ValueError('A finite positive cost bound is required')
        amount = int((upper_usd * 1_000_000_000).to_integral_value(rounding=ROUND_CEILING))
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute('SELECT id FROM costs WHERE id=?', (request_id,)).fetchone():
                raise ValueError('Duplicate request; never dispatch twice')
            total = db.execute('SELECT COALESCE(SUM(COALESCE(actual,reserved)),0) FROM costs').fetchone()[0]
            if total + amount > self.limit:
                raise BudgetExceeded('Experiment allowance reached; paid calls stopped')
            db.execute('INSERT INTO costs(id,reserved) VALUES (?,?)', (request_id, amount))

    def settle(self, request_id: str, known_usd: Decimal | None):
        if known_usd is None:
            return  # Unknown billing keeps its entire reservation across restarts.
        actual = int((known_usd * 1_000_000_000).to_integral_value(rounding=ROUND_CEILING))
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT * FROM costs WHERE id=?', (request_id,)).fetchone()
            if not row or row['settled']:
                return
            if actual < 0 or actual > row['reserved']:
                raise ValueError('Usage exceeds reserved bound; reconciliation required')
            db.execute('UPDATE costs SET actual=?,settled=1 WHERE id=?', (actual, request_id))

    def usage(self):
        with self.connect() as db:
            r = db.execute('SELECT COALESCE(SUM(COALESCE(actual,reserved)),0), COALESCE(SUM(actual),0), COALESCE(SUM(CASE WHEN settled=0 THEN reserved ELSE 0 END),0) FROM costs').fetchone()
            return dict(limit_usd=self.limit/1e9, committed_usd=r[0]/1e9, known_usd=r[1]/1e9, reserved_usd=r[2]/1e9)
