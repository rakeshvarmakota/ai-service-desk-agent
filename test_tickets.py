"""Tests for where the ticket database lives."""
import importlib
import os
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import tickets


class TicketStorageTests(unittest.TestCase):
    def test_env_variable_sets_the_database_path(self):
        with tempfile.TemporaryDirectory() as folder:
            wanted = str(Path(folder) / "data" / "t.db")
            with patch.dict(os.environ, {"TICKETS_DB": wanted}):
                reloaded = importlib.reload(tickets)
                self.assertEqual(Path(wanted), reloaded.DB_PATH)
        importlib.reload(tickets)

    def test_missing_folder_is_created_and_tickets_persist(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "new" / "folder" / "t.db"
            with patch.object(tickets, "DB_PATH", path):
                ticket = tickets.create_ticket("Sam", "VPN", "VPN drops")
                self.assertTrue(path.exists())
                # A second connection (like a restarted app) still sees it.
                with closing(tickets.connect()) as connection:
                    count = connection.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
                self.assertEqual(1, count)
                self.assertIsNotNone(ticket)


if __name__ == "__main__":
    unittest.main()