-- FrontDesk AI database schema (SQLite).
-- Dates are ISO text 'YYYY-MM-DD' (D-24); money is whole minor units (D-23).
-- The CHECK / UNIQUE / FOREIGN KEY lines are a second safety net behind the
-- tools (D-03): even buggy code cannot store an impossible booking.

-- Facts about this database: which hotel it was seeded for, and the date
-- the sample data treats as "today".
CREATE TABLE meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Copied from the hotel's settings file when the database is seeded.
-- We track how many rooms of each type exist, not individual room numbers (D-25).
CREATE TABLE room_types (
    code         TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    capacity     INTEGER NOT NULL CHECK (capacity >= 1),
    total_rooms  INTEGER NOT NULL CHECK (total_rooms >= 1),
    nightly_rate INTEGER NOT NULL CHECK (nightly_rate > 0)
);

CREATE TABLE guests (
    id    INTEGER PRIMARY KEY,
    name  TEXT NOT NULL,
    phone TEXT NOT NULL UNIQUE      -- digits with country code, e.g. +15550100001
);

CREATE TABLE bookings (
    id          TEXT PRIMARY KEY,   -- e.g. SEA-1001
    guest_id    INTEGER NOT NULL REFERENCES guests(id),
    room_type   TEXT NOT NULL REFERENCES room_types(code),
    check_in    TEXT NOT NULL,
    check_out   TEXT NOT NULL,
    num_guests  INTEGER NOT NULL CHECK (num_guests >= 1),
    total       INTEGER NOT NULL CHECK (total > 0),
    amount_paid INTEGER NOT NULL DEFAULT 0 CHECK (amount_paid BETWEEN 0 AND total),
    status      TEXT NOT NULL DEFAULT 'confirmed'
                CHECK (status IN ('confirmed', 'cancelled')),
    created_on  TEXT NOT NULL,
    cancelled_on TEXT,
    CHECK (check_out > check_in),   -- ISO dates sort correctly as text
    CHECK ((status = 'cancelled') = (cancelled_on IS NOT NULL))
);

-- Speeds up "which bookings overlap these dates for this room type?"
CREATE INDEX idx_bookings_room_dates ON bookings (room_type, check_in, check_out);

-- One row per cancelled booking. UNIQUE(booking_id) means the database
-- itself refuses a second refund for the same booking.
CREATE TABLE refunds (
    id         INTEGER PRIMARY KEY,
    booking_id TEXT NOT NULL UNIQUE REFERENCES bookings(id),
    amount     INTEGER NOT NULL CHECK (amount >= 0),
    charged    INTEGER NOT NULL CHECK (charged >= 0),  -- what the hotel kept
    reason     TEXT NOT NULL,
    created_on TEXT NOT NULL
);

-- Requests handed to a human at the front desk.
CREATE TABLE tickets (
    id          INTEGER PRIMARY KEY,
    booking_id  TEXT REFERENCES bookings(id),  -- optional: not every request has one
    guest_phone TEXT,
    category    TEXT NOT NULL,
    summary     TEXT NOT NULL,
    urgent      INTEGER NOT NULL DEFAULT 0 CHECK (urgent IN (0, 1)),
    status      TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'closed')),
    created_on  TEXT NOT NULL
);
