"""Data loader - Shared by all team members."""

import pandas as pd
from pathlib import Path
from core.config import (
    RATINGS_FILE, MOVIES_FILE, TAGS_FILE,
    GENOME_SCORES_FILE, GENOME_TAGS_FILE
)


class DataLoader:
    """Load MovieLens 25M dataset files.

    Usage:
        loader = DataLoader()
        ratings = loader.ratings
        movies = loader.movies
    """

    def __init__(self, data_dir=None):
        """Initialize DataLoader.

        Args:
            data_dir: Directory containing CSV files (defaults to config DATA_DIR)
        """
        self.data_dir = Path(data_dir) if data_dir else RATINGS_FILE.parent
        self._ratings = None
        self._movies = None
        self._tags = None
        self._genome_scores = None
        self._genome_tags = None

    @property
    def ratings(self):
        """Load ratings.csv (lazy loading).

        Returns:
            DataFrame with userId, movieId, rating, timestamp
        """
        if self._ratings is None:
            path = self.data_dir / "ratings.csv"
            self._ratings = pd.read_csv(path)
        return self._ratings

    @property
    def movies(self):
        """Load movies.csv (lazy loading).

        Returns:
            DataFrame with movieId, title, genres
        """
        if self._movies is None:
            path = self.data_dir / "movies.csv"
            self._movies = pd.read_csv(path)
        return self._movies

    @property
    def tags(self):
        """Load tags.csv (lazy loading).

        Returns:
            DataFrame with userId, movieId, tag, timestamp
        """
        if self._tags is None:
            path = self.data_dir / "tags.csv"
            self._tags = pd.read_csv(path)
        return self._tags

    @property
    def genome_scores(self):
        """Load genome-scores.csv (lazy loading).

        Returns:
            DataFrame with movieId, tagId, relevance
        """
        if self._genome_scores is None:
            path = self.data_dir / "genome-scores.csv"
            self._genome_scores = pd.read_csv(path)
        return self._genome_scores

    @property
    def genome_tags(self):
        """Load genome-tags.csv (lazy loading).

        Returns:
            DataFrame with tagId, tag
        """
        if self._genome_tags is None:
            path = self.data_dir / "genome-tags.csv"
            self._genome_tags = pd.read_csv(path)
        return self._genome_tags

    def load_ratings_sample(self, nrows=500000):
        """Load ratings with row limit.

        Args:
            nrows: Number of rows to load

        Returns:
            DataFrame with sample of ratings
        """
        path = self.data_dir / "ratings.csv"
        return pd.read_csv(path, nrows=nrows)

    def load_genome_scores_sample(self, nrows=500000):
        """Load genome scores with row limit.

        Args:
            nrows: Number of rows to load

        Returns:
            DataFrame with sample of genome scores
        """
        path = self.data_dir / "genome-scores.csv"
        return pd.read_csv(path, nrows=nrows)

    def get_info(self):
        """Print dataset information."""
        print(f"Ratings: {len(self.ratings):,} rows")
        print(f"Movies: {len(self.movies):,} rows")
        print(f"Tags: {len(self.tags):,} rows")
        print(f"Genome Scores: {len(self.genome_scores):,} rows")
        print(f"\nRatings range: {self.ratings['rating'].min()} - {self.ratings['rating'].max()}")
        print(f"Unique users: {self.ratings['userId'].nunique():,}")
        print(f"Unique movies: {self.ratings['movieId'].nunique():,}")
