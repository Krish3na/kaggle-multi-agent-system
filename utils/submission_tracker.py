"""
Submission Tracker

SQLite database for tracking submissions and enforcing limits.
"""

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional


class SubmissionTracker:
    """Track Kaggle submissions in SQLite database."""
    
    def __init__(self, db_path: Path):
        """
        Initialize submission tracker.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._create_tables()
    
    def _create_tables(self):
        """Create database tables if they don't exist."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Submissions table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS submissions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    competition_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    model_name TEXT,
                    cv_score REAL,
                    lb_score REAL,
                    rank INTEGER,
                    submission_file TEXT,
                    submission_message TEXT,
                    notes TEXT
                )
            ''')
            
            # Create index on competition_id and timestamp
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_competition_timestamp 
                ON submissions(competition_id, timestamp DESC)
            ''')
            
            conn.commit()
    
    def add_submission(self, competition_id: str, model_name: str, 
                      cv_score: float, submission_file: str,
                      submission_message: str = '', lb_score: Optional[float] = None,
                      rank: Optional[int] = None, notes: str = ''):
        """
        Add a new submission record.
        
        Args:
            competition_id: Kaggle competition ID
            model_name: Name of the model used
            cv_score: Cross-validation score
            submission_file: Path to submission file
            submission_message: Submission message
            lb_score: Leaderboard score (if available)
            rank: Leaderboard rank (if available)
            notes: Additional notes
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO submissions 
                (competition_id, timestamp, model_name, cv_score, lb_score, 
                 rank, submission_file, submission_message, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                competition_id,
                datetime.now().isoformat(),
                model_name,
                cv_score,
                lb_score,
                rank,
                submission_file,
                submission_message,
                notes
            ))
            
            conn.commit()
    
    def update_submission_score(self, competition_id: str, timestamp: str,
                               lb_score: float, rank: Optional[int] = None):
        """
        Update submission with leaderboard score.
        
        Args:
            competition_id: Competition ID
            timestamp: Submission timestamp
            lb_score: Leaderboard score
            rank: Leaderboard rank
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                UPDATE submissions 
                SET lb_score = ?, rank = ?
                WHERE competition_id = ? AND timestamp = ?
            ''', (lb_score, rank, competition_id, timestamp))
            
            conn.commit()
    
    def get_recent_submissions(self, competition_id: str, 
                              hours: int = 24) -> List[Dict[str, Any]]:
        """
        Get recent submissions for a competition.
        
        Args:
            competition_id: Competition ID
            hours: Number of hours to look back
            
        Returns:
            List of submission dictionaries
        """
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT * FROM submissions
                WHERE competition_id = ? AND timestamp >= ?
                ORDER BY timestamp DESC
            ''', (competition_id, cutoff_time.isoformat()))
            
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
    
    def get_best_submission(self, competition_id: str) -> Optional[Dict[str, Any]]:
        """
        Get best submission by leaderboard score.
        
        Args:
            competition_id: Competition ID
            
        Returns:
            Best submission dictionary or None
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT * FROM submissions
                WHERE competition_id = ? AND lb_score IS NOT NULL
                ORDER BY lb_score DESC
                LIMIT 1
            ''', (competition_id,))
            
            row = cursor.fetchone()
            return dict(row) if row else None
    
    def get_all_submissions(self, competition_id: str) -> List[Dict[str, Any]]:
        """
        Get all submissions for a competition.
        
        Args:
            competition_id: Competition ID
            
        Returns:
            List of all submissions
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT * FROM submissions
                WHERE competition_id = ?
                ORDER BY timestamp DESC
            ''', (competition_id,))
            
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
    
    def get_submission_count(self, competition_id: str, hours: int = 24) -> int:
        """
        Get count of submissions in time window.
        
        Args:
            competition_id: Competition ID
            hours: Time window in hours
            
        Returns:
            Number of submissions
        """
        recent = self.get_recent_submissions(competition_id, hours)
        return len(recent)
