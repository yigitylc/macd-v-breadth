import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from app import (
    _clean_tickers,
    build_active_membership_mask,
    calculate_macdv_breadth,
    download_data_chunked,
    merge_fallback_ohlc,
    normalize_membership_intervals,
    period_options,
)


class MembershipMaskTests(unittest.TestCase):
    def test_reentry_intervals_and_ticker_normalization(self):
        raw = pd.DataFrame({
            'ticker': ['AAA', 'AAA', 'BRK.B'],
            'start_date': ['2020-01-02', '2020-01-05', '2020-01-03'],
            'end_date': ['2020-01-03', '2020-01-06', None],
        })
        intervals = normalize_membership_intervals(raw)
        dates = pd.date_range('2020-01-01', '2020-01-07', freq='D')

        mask = build_active_membership_mask(intervals, dates, ['AAA', 'BRK-B'])

        self.assertFalse(mask.loc['2020-01-01', 'AAA'])
        self.assertTrue(mask.loc['2020-01-02', 'AAA'])
        self.assertTrue(mask.loc['2020-01-03', 'AAA'])
        self.assertFalse(mask.loc['2020-01-04', 'AAA'])
        self.assertTrue(mask.loc['2020-01-05', 'AAA'])
        self.assertTrue(mask.loc['2020-01-06', 'AAA'])
        self.assertFalse(mask.loc['2020-01-07', 'AAA'])
        self.assertTrue(mask.loc['2020-01-03', 'BRK-B'])

    def test_clean_tickers_preserves_alphabet_share_classes_by_default(self):
        self.assertEqual(
            _clean_tickers(['GOOG', 'GOOGL', 'BRK.B', 'BRK-B']),
            ['GOOG', 'GOOGL', 'BRK-B']
        )


class BreadthDenominatorTests(unittest.TestCase):
    def test_date_specific_denominator_excludes_inactive_and_invalid_signals(self):
        dates = pd.date_range('2020-01-01', periods=3, freq='D')
        columns = ['AAA', 'BBB', 'CCC']
        macdv = pd.DataFrame(
            [[10.0, -10.0, 80.0], [20.0, -20.0, -80.0], [np.nan, 30.0, -30.0]],
            index=dates,
            columns=columns,
        )
        signal = pd.DataFrame(0.0, index=dates, columns=columns)
        hist = macdv.copy()
        active = pd.DataFrame(
            [[True, True, False], [True, True, True], [False, True, True]],
            index=dates,
            columns=columns,
        )
        valid_ohlc = pd.DataFrame(
            [[True, True, True], [True, False, True], [True, True, False]],
            index=dates,
            columns=columns,
        )

        out = calculate_macdv_breadth(
            macdv,
            signal,
            hist,
            extreme_threshold=100.0,
            strong_threshold=50.0,
            hist_ob_threshold=40.0,
            hist_os_threshold=-40.0,
            active_mask=active,
            valid_ohlc_mask=valid_ohlc,
        )

        self.assertEqual(out['ActiveConstituents'].tolist(), [2, 3, 2])
        self.assertEqual(out['BreadthDenominator'].tolist(), [2, 2, 1])
        self.assertEqual(out['MacBull'].tolist(), [1, 1, 1])
        self.assertEqual(out['MacBear'].tolist(), [1, 1, 0])
        self.assertAlmostEqual(out.loc[dates[1], 'MacBull%'], 50.0)
        self.assertAlmostEqual(out.loc[dates[1], 'StrongBear%'], 50.0)

    def test_zero_denominator_returns_nan_percentages(self):
        dates = pd.date_range('2020-01-01', periods=1, freq='D')
        macdv = pd.DataFrame([[1.0]], index=dates, columns=['AAA'])
        signal = pd.DataFrame([[0.0]], index=dates, columns=['AAA'])
        hist = pd.DataFrame([[1.0]], index=dates, columns=['AAA'])
        active = pd.DataFrame([[False]], index=dates, columns=['AAA'])
        valid_ohlc = pd.DataFrame([[True]], index=dates, columns=['AAA'])

        out = calculate_macdv_breadth(
            macdv,
            signal,
            hist,
            extreme_threshold=100.0,
            strong_threshold=50.0,
            hist_ob_threshold=40.0,
            hist_os_threshold=-40.0,
            active_mask=active,
            valid_ohlc_mask=valid_ohlc,
        )

        self.assertEqual(out.loc[dates[0], 'BreadthDenominator'], 0)
        self.assertTrue(np.isnan(out.loc[dates[0], 'MacBull%']))

    def test_new_ticker_enters_denominator_only_after_signal_is_valid(self):
        dates = pd.date_range('2020-01-01', periods=5, freq='D')
        columns = ['OLD', 'NEW', 'TOO_NEW']
        macdv = pd.DataFrame(
            [
                [10.0, np.nan, np.nan],
                [10.0, np.nan, np.nan],
                [10.0, 20.0, np.nan],
                [10.0, 20.0, np.nan],
                [10.0, 20.0, np.nan],
            ],
            index=dates,
            columns=columns,
        )
        signal = pd.DataFrame(
            [
                [0.0, np.nan, np.nan],
                [0.0, np.nan, np.nan],
                [0.0, 0.0, np.nan],
                [0.0, 0.0, np.nan],
                [0.0, 0.0, np.nan],
            ],
            index=dates,
            columns=columns,
        )
        hist = macdv - signal
        valid_ohlc = pd.DataFrame(True, index=dates, columns=columns)

        out = calculate_macdv_breadth(
            macdv,
            signal,
            hist,
            extreme_threshold=100.0,
            strong_threshold=50.0,
            hist_ob_threshold=40.0,
            hist_os_threshold=-40.0,
            valid_ohlc_mask=valid_ohlc,
        )

        self.assertEqual(out['BreadthDenominator'].tolist(), [1, 1, 2, 2, 2])
        self.assertEqual(out['MacBull'].tolist(), [1, 1, 2, 2, 2])


class FallbackMergeTests(unittest.TestCase):
    def test_fallback_merge_fills_missing_without_overwriting_yahoo(self):
        dates = pd.date_range('2020-01-01', periods=2, freq='D')
        base = {
            field: pd.DataFrame({'AAA': [1.0, np.nan]}, index=dates)
            for field in ['High', 'Low', 'Close']
        }
        fallback = {
            field: pd.DataFrame({'AAA': [9.0, 2.0]}, index=dates)
            for field in ['High', 'Low', 'Close']
        }

        merged = merge_fallback_ohlc(base, fallback)

        for field in ['High', 'Low', 'Close']:
            self.assertEqual(merged[field].loc[dates[0], 'AAA'], 1.0)
            self.assertEqual(merged[field].loc[dates[1], 'AAA'], 2.0)


class ProductionOptionsTests(unittest.TestCase):
    def test_production_period_options_disable_max_and_add_2y_4y(self):
        self.assertEqual(list(period_options.keys()), ['1Y', '2Y', '3Y', '4Y', '5Y', '10Y'])
        self.assertNotIn('Max', period_options)


class DownloadHandlingTests(unittest.TestCase):
    @staticmethod
    def _mock_yfinance_frame():
        dates = pd.date_range('2020-01-01', periods=150, freq='D')
        fields = ['High', 'Low', 'Close']
        tickers = ['AAA', 'BBB']
        columns = pd.MultiIndex.from_product([fields, tickers])
        data = pd.DataFrame(index=dates, columns=columns, dtype=float)
        for field in fields:
            data[(field, 'AAA')] = np.arange(150, dtype=float) + 10
            data[(field, 'BBB')] = np.nan
            data.loc[dates[120]:, (field, 'BBB')] = np.arange(30, dtype=float) + 20
        return data

    def test_partial_history_ticker_is_kept_and_not_backfilled(self):
        class DummyProgress:
            def progress(self, *args, **kwargs):
                return None

            def empty(self):
                return None

        with patch('app.st.progress', return_value=DummyProgress()), \
             patch('app.yf.download', return_value=self._mock_yfinance_frame()), \
             patch('app.fetch_stooq_ohlc', side_effect=AssertionError('Stooq should not run')):
            close_df, ohlc_dict, stats = download_data_chunked(
                ['AAA', 'BBB'],
                pd.Timestamp('2020-01-01'),
                pd.Timestamp('2020-05-31'),
                chunk_size=50,
            )

        self.assertIn('BBB', close_df.columns)
        self.assertEqual(stats['partial_history_kept'], 1)
        self.assertEqual(stats['final_count'], 2)
        self.assertTrue(np.isnan(close_df.loc[pd.Timestamp('2020-01-01'), 'BBB']))
        self.assertFalse(ohlc_dict['ValidOHLC'].loc[pd.Timestamp('2020-01-01'), 'BBB'])
        self.assertTrue(ohlc_dict['ValidOHLC'].loc[pd.Timestamp('2020-04-30'), 'BBB'])


if __name__ == '__main__':
    unittest.main()
