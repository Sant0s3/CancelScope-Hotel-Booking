"""CancelScope evidence and exploratory analysis.

This script reproduces the original data-quality decisions, exploratory summaries,
statistical tests, validation checks, and visual outputs with a reorganized
implementation. Run it from the project directory containing check_data.py
and the data/ folder.
"""

import re as scope_re
import time as scope_time
from pathlib import Path as scope_Path
import matplotlib.pyplot as scope_plt
import numpy as scope_np
import pandas as scope_pd
import plotly.express as scope_px
import seaborn as scope_sns
from matplotlib.ticker import FuncFormatter as scope_FuncFormatter
from scipy import stats as scope_stats
from data_audit import (
    MONTH_LABELS as scope_month_order,
    load_records as scope_load_source,
    run_audit as scope_run_quality_audit,
)
scope_PROJECT_DIR = scope_Path(__file__).resolve().parent
scope_PLOT_DIR = scope_PROJECT_DIR / 'figures'
scope_PLOT_DIR.mkdir(exist_ok=True)
scope_MAIN_SEED = 42
scope_CHECK_SEED = 7
scope_SIGNIFICANCE = 0.05
scope_SMALL_GROUP_LIMIT = 100
scope_BOOTSTRAP_ROUNDS = 5000
scope_SHUFFLE_ROUNDS = 5000
scope_BAND_EDGES = [-1, 7, 30, 90, 180, 365, scope_np.inf]
scope_BAND_NAMES = ['0-7', '8-30', '31-90', '91-180', '181-365', '366+']
scope_OUTCOME_COLUMNS = {'reservation_status': 'it is the outcome itself (Canceled or No-Show = is_canceled 1)', 'reservation_status_date': 'it is the date the last status was set, i.e. the cancellation date for cancelled bookings', 'assigned_room_type': 'the room is assigned at check-in, which a cancelled booking never reaches', 'required_car_parking_spaces': 'it is filled in at arrival: no booking with a parking space is cancelled', 'booking_changes': 'it counts changes up to check-in or cancellation, so part of it comes after the outcome', 'total_of_special_requests': 'requests can be added until arrival, so early cancellations had less time to make them'}
scope_BLUE, scope_ORANGE, scope_GREEN = ('#257de0', '#f47230', '#00b894')
scope_GREY, scope_DARK = ('#b4b4b4', '#333333')
scope_PALE_BLUE = '#9ec5f0'
scope_BY_HOTEL = {'City Hotel': scope_BLUE, 'Resort Hotel': scope_ORANGE}
scope_BY_DEPOSIT = {'No Deposit': scope_BLUE, 'Non Refund': scope_ORANGE, 'Refundable': scope_GREEN}
scope_PERCENT_AXIS = scope_FuncFormatter(lambda scope_value, scope_: f'{scope_value:.0%}')
scope_pd.set_option('display.width', 140)
scope_pd.set_option('display.max_columns', 30)
scope_sns.set_theme(style='whitegrid')
scope_plt.rcParams['text.parse_math'] = False

def scope_group_cancellations(scope_frame, scope_keys):
    """Bookings, cancellations and rate per group, with a small-group flag."""
    scope_summary = scope_frame.groupby(scope_keys, observed=True)['is_canceled'].agg(n='count', cancelled='sum', rate='mean')
    scope_summary['small'] = scope_summary['n'] < scope_SMALL_GROUP_LIMIT
    return scope_summary

def scope_print_rates(scope_summary):
    """Print a rate table with the rate in percent."""
    scope_shown = scope_summary.copy()
    scope_shown['rate'] = (scope_shown['rate'] * 100).round(2)
    print(scope_shown.to_string(), '\n')

def scope_add_lead_band(scope_frame):
    """Return a copy with the lead time cut into bands."""
    return scope_frame.assign(lead_band=scope_pd.cut(scope_frame['lead_time'], bins=scope_BAND_EDGES, labels=scope_BAND_NAMES))

def scope_wald_interval(scope_events, scope_total):
    scope_share = scope_events / scope_total
    scope_margin = 1.96 * scope_np.sqrt(scope_share * (1 - scope_share) / scope_total)
    return (scope_share, scope_share - scope_margin, scope_share + scope_margin)

def scope_gap_interval(scope_events_a, scope_total_a, scope_events_b, scope_total_b):
    """Difference of two proportions (a minus b) with a 95% interval."""
    scope_share_a, scope_share_b = (scope_events_a / scope_total_a, scope_events_b / scope_total_b)
    scope_margin = 1.96 * scope_np.sqrt(scope_share_a * (1 - scope_share_a) / scope_total_a + scope_share_b * (1 - scope_share_b) / scope_total_b)
    scope_gap = scope_share_a - scope_share_b
    return (scope_gap, scope_gap - scope_margin, scope_gap + scope_margin)

def scope_z_test(scope_events_a, scope_total_a, scope_events_b, scope_total_b, scope_alternative='two-sided'):
    """Two-proportion z-test; any other alternative means 'a is greater'."""
    scope_pooled = (scope_events_a + scope_events_b) / (scope_total_a + scope_total_b)
    scope_spread = scope_np.sqrt(scope_pooled * (1 - scope_pooled) * (1 / scope_total_a + 1 / scope_total_b))
    scope_z_score = (scope_events_a / scope_total_a - scope_events_b / scope_total_b) / scope_spread
    scope_p_value = 2 * scope_stats.norm.sf(abs(scope_z_score)) if scope_alternative == 'two-sided' else scope_stats.norm.sf(scope_z_score)
    return (scope_z_score, scope_p_value)

def scope_resample_medians(scope_sample, scope_generator, scope_rounds=scope_BOOTSTRAP_ROUNDS):
    scope_results = scope_np.empty(scope_rounds)
    for scope_turn in range(scope_rounds):
        scope_results[scope_turn] = scope_np.median(scope_generator.choice(scope_sample, size=len(scope_sample), replace=True))
    return scope_results

def scope_rank_interval(scope_sample):
    """Distribution-free interval for the median from binomial order statistics."""
    scope_ranked = scope_np.sort(scope_sample)
    scope_size = len(scope_ranked)
    scope_cut = int(scope_stats.binom.ppf(0.025, scope_size, 0.5))
    return (scope_ranked[scope_cut - 1], scope_ranked[scope_size - scope_cut])

def scope_shuffle_p_value(scope_first, scope_second, scope_generator, scope_rounds=scope_SHUFFLE_ROUNDS):
    """Two-sided permutation test for a difference in means."""
    scope_mixed = scope_np.concatenate([scope_first, scope_second])
    scope_real_gap = abs(scope_first.mean() - scope_second.mean())
    scope_extreme = 0
    for scope_ in range(scope_rounds):
        scope_order = scope_generator.permutation(scope_mixed)
        scope_extreme += abs(scope_order[:len(scope_first)].mean() - scope_order[len(scope_first):].mean()) >= scope_real_gap
    return (scope_extreme + 1) / (scope_rounds + 1)

def scope_export_figure(scope_figure, scope_filename):
    scope_figure.savefig(scope_PLOT_DIR / scope_filename, dpi=150, bbox_inches='tight')
    scope_plt.close(scope_figure)
    print('saved figures/' + scope_filename)

def scope_describe_numeric(scope_series, scope_label):
    """Print summary statistics and return the 1.5 x IQR fences."""
    scope_first_q, scope_third_q = scope_series.quantile([0.25, 0.75])
    scope_spread = scope_third_q - scope_first_q
    scope_low_fence, scope_high_fence = (scope_first_q - 1.5 * scope_spread, scope_third_q + 1.5 * scope_spread)
    print(f'--- {scope_label} (n = {len(scope_series)}) ---')
    print(scope_series.describe().round(2).to_string())
    print(f'skew {scope_series.skew():.2f} | Q1 {scope_first_q:g} | Q3 {scope_third_q:g} | IQR {scope_spread:g} | fences {scope_low_fence:g} and {scope_high_fence:g}')
    print(f'below the lower fence: {(scope_series < scope_low_fence).sum()} | above the upper fence: {(scope_series > scope_high_fence).sum()}')
    print(f'mean {scope_series.mean():.2f} vs median {scope_series.median()}')
    return (scope_low_fence, scope_high_fence)

def scope_plot_distribution(scope_series, scope_label, scope_unit, scope_filename, scope_headline):
    """Two histograms and a box plot side by side."""
    scope_figure, scope_panels = scope_plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={'width_ratios': [1, 1, 0.8]})
    for scope_panel, scope_bin_count in zip(scope_panels[:2], [20, 80]):
        scope_sns.histplot(x=scope_series, bins=scope_bin_count, color=scope_BLUE, ax=scope_panel)
        scope_panel.axvline(scope_series.median(), color=scope_DARK, linestyle='--', label=f'median {scope_series.median():g}')
        scope_panel.set_title(f'CancelScope evidence | Histogram, {scope_bin_count} bins')
        scope_panel.set_xlabel(f'Booking metric: {scope_label} ({scope_unit})')
        scope_panel.set_ylabel('Booking metric: Number of bookings')
        scope_panel.legend(frameon=False)
    scope_sns.boxplot(x=scope_series, color=scope_BLUE, fill=False, ax=scope_panels[2])
    scope_panels[2].set_title('CancelScope evidence | Box plot (whiskers at 1.5 x IQR)')
    scope_panels[2].set_xlabel(f'Booking metric: {scope_label} ({scope_unit})')
    scope_figure.suptitle(scope_headline, fontsize=13)
    scope_figure.tight_layout()
    scope_export_figure(scope_figure, scope_filename)

def scope_draw_ranked_rates(scope_panel, scope_summary, scope_heading, scope_baseline):
    """Horizontal bars sorted by rate, with a dashed baseline."""
    scope_ranked = scope_summary.sort_values('rate')
    scope_shades = [scope_GREY if scope_flag else scope_BLUE for scope_flag in scope_ranked['small']]
    scope_drawn = scope_panel.barh(scope_ranked.index.astype(str), scope_ranked['rate'], color=scope_shades)
    scope_notes = [f"{scope_rate:.1%}  (n = {scope_count:,}{(', too small' if scope_flag else '')})" for scope_rate, scope_count, scope_flag in zip(scope_ranked['rate'], scope_ranked['n'], scope_ranked['small'])]
    scope_panel.bar_label(scope_drawn, labels=scope_notes, padding=4, fontsize=9)
    scope_panel.axvline(scope_baseline, color=scope_DARK, linestyle='--', linewidth=1)
    scope_panel.set_xlim(0, 1.3)
    scope_panel.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    scope_panel.xaxis.set_major_formatter(scope_PERCENT_AXIS)
    scope_panel.set_xlabel('Booking metric: Cancellation rate (% of bookings)')
    scope_panel.set_title(scope_heading)
scope_generator = scope_np.random.default_rng(scope_MAIN_SEED)
scope_started_at = scope_time.perf_counter()
scope_run_quality_audit()
scope_raw = scope_load_source()
scope_decisions = []

def scope_record_decision(scope_item, scope_rows, scope_decision, scope_reason):
    scope_decisions.append({'item': scope_item, 'rows': int(scope_rows), 'decision': scope_decision, 'reason': scope_reason})
scope_record_decision('agent: text NULL', scope_raw['agent'].isna().sum(), "Keep, read as 'no agent'", 'NULL means not applicable; agent is not used as a split')
scope_record_decision('company: text NULL', scope_raw['company'].isna().sum(), "Keep, read as 'no company'", 'NULL means not applicable; company is not used')
scope_record_decision('country: text NULL', scope_raw['country'].isna().sum(), 'Keep, country unknown', 'country is not used')
scope_record_decision('children: text NA', scope_raw['children'].isna().sum(), 'Keep row, value left missing', 'children is not used in any rate')
scope_record_decision('Exact duplicate rows', scope_raw.duplicated().sum(), 'Keep, rate shown both ways', 'no booking ID; copies are mostly Groups and Offline TA/TO bookings of identical rooms')
scope_suspect_price = (scope_raw['adr'] < 0) | (scope_raw['adr'] > 1000)
scope_record_decision('adr below 0 or above 1,000', scope_suspect_price.sum(), 'Keep row, adr shown with and without', 'one negative rate and one rate of 5,400 look like entry errors; adr is not used as a split')
scope_record_decision('Leakage columns', len(scope_OUTCOME_COLUMNS), 'Exclude columns', 'they record the outcome or happen after it')
scope_record_decision('market_segment Undefined', (scope_raw['market_segment'] == 'Undefined').sum(), 'Keep, flagged', f'fewer than {scope_SMALL_GROUP_LIMIT} bookings: not interpreted and left out of the chi-square test')
scope_repeated_row = scope_raw.duplicated()
scope_clean = scope_raw.drop(columns=list(scope_OUTCOME_COLUMNS))
print('\nExcluded columns (they record the outcome or happen after it):')
for scope_name, scope_why in scope_OUTCOME_COLUMNS.items():
    print(f'  {scope_name}: {scope_why}')
print('Columns left for the analysis:', scope_clean.shape[1])
scope_train = scope_add_lead_band(scope_clean[scope_clean['arrival_date_year'] <= 2016])
scope_train['arrival_date_month'] = scope_pd.Categorical(scope_train['arrival_date_month'], categories=scope_month_order, ordered=True)
scope_record_decision('Arrivals in 2017', (scope_clean['arrival_date_year'] == 2017).sum(), 'Set aside as holdout', 'used once, in section 9, to confirm one hypothesis')
print(f'\nExploration set (arrivals 2015-2016): {len(scope_train)} bookings')
scope_train_distinct = scope_train[~scope_repeated_row.loc[scope_train.index]]
print(f"Exploration rate with duplicates:    {scope_train['is_canceled'].mean():.2%} (n = {len(scope_train)})")
print(f"Exploration rate without duplicates: {scope_train_distinct['is_canceled'].mean():.2%} (n = {len(scope_train_distinct)})")
print('\nData-quality decisions:')
with scope_pd.option_context('display.max_colwidth', 90):
    print(scope_pd.DataFrame(scope_decisions).to_string(index=False))
scope_lead_days = scope_train['lead_time']
scope_, scope_lead_high_fence = scope_describe_numeric(scope_lead_days, 'lead_time')
scope_very_early = scope_lead_days > scope_lead_high_fence
print(f"cancellation rate above the fence: {scope_train.loc[scope_very_early, 'is_canceled'].mean():.2%} (n = {scope_very_early.sum()}) | at or below: {scope_train.loc[~scope_very_early, 'is_canceled'].mean():.2%} (n = {(~scope_very_early).sum()})")
print(f'median lead time without the above-fence bookings: {scope_lead_days[~scope_very_early].median()}')
print('Decision: keep all lead times. Bookings up to two years ahead are plausible for groups and tour operators,\nand they are part of the question. Median and IQR are reported because the variable is right-skewed.\n')
scope_plot_distribution(scope_lead_days, 'Lead time', 'days', 'booking_lead_time_distribution.png', f'Lead time is right-skewed: median {scope_lead_days.median():g} days, mean {scope_lead_days.mean():.1f} days (n = {len(scope_lead_days):,})')
scope_price = scope_train['adr']
scope_describe_numeric(scope_price, 'adr, all rows')
scope_extreme_price = (scope_price < 0) | (scope_price > 1000)
scope_usual_price = scope_price[~scope_extreme_price]
print('rows with adr below 0 or above 1,000:', scope_price[scope_extreme_price].tolist())
scope_describe_numeric(scope_usual_price, 'adr without those rows')
print('adr equal to 0:', (scope_price == 0).sum())
print(f'Decision: show both. Without {scope_extreme_price.sum()} suspect row(s) the median ({scope_usual_price.median():g}) and IQR stay the same,\nbut the skew drops from {scope_price.skew():.2f} to {scope_usual_price.skew():.2f}: one entry drives the skew. The rows stay in the data\nbecause adr is not used to split cancellation rates.\n')
scope_plot_distribution(scope_usual_price, 'Average daily rate', 'per night, currency as recorded', 'daily_rate_distribution_diagnostics.png', f'Average daily rate is right-skewed (median {scope_usual_price.median():g}); zoomed view: {scope_extreme_price.sum()} value above 1,000 not drawn (n = {len(scope_usual_price):,})')
scope_CATEGORY_COLUMNS = ['hotel', 'deposit_type', 'market_segment', 'customer_type']
for scope_name in scope_CATEGORY_COLUMNS:
    scope_sizes = scope_train[scope_name].value_counts()
    print(scope_pd.DataFrame({'bookings': scope_sizes, 'share': (scope_sizes / len(scope_train)).round(3)}).to_string(), '\n')
scope_figure, scope_panels = scope_plt.subplots(2, 2, figsize=(13, 8))
for scope_panel, scope_name in zip(scope_panels.flat, scope_CATEGORY_COLUMNS):
    scope_sizes = scope_train[scope_name].value_counts()
    scope_sns.countplot(data=scope_train, y=scope_name, order=scope_sizes.index, color=scope_BLUE, ax=scope_panel)
    scope_panel.bar_label(scope_panel.containers[0], fmt='{:,.0f}', padding=3)
    scope_panel.set_xlim(0, scope_sizes.max() * 1.2)
    scope_panel.set_xlabel('Booking metric: Number of bookings')
    scope_panel.set_ylabel('Booking metric: ')
    scope_panel.set_title(scope_name)
scope_figure.suptitle(f'CancelScope evidence | Most bookings are City Hotel, No Deposit, Online TA and Transient (n = {len(scope_train):,}, 2015-2016)', fontsize=13)
scope_figure.tight_layout()
scope_export_figure(scope_figure, 'booking_mix_category_overview.png')
scope_base_rate = scope_train['is_canceled'].mean()
scope_summaries = {}
for scope_name in ['hotel', 'lead_band', 'deposit_type', 'market_segment', 'customer_type']:
    scope_summaries[scope_name] = scope_group_cancellations(scope_train, scope_name)
    print(f'Cancellation rate by {scope_name} (rate in %):')
    scope_print_rates(scope_summaries[scope_name])
    assert scope_summaries[scope_name]['n'].sum() == len(scope_train)
print('Lead-time band inside each hotel (rate in %):')
scope_print_rates(scope_group_cancellations(scope_train, ['hotel', 'lead_band']))
scope_by_segment = scope_summaries['market_segment']
scope_leading_segment = scope_by_segment[~scope_by_segment['small']]['rate'].idxmax()
scope_figure, scope_panel = scope_plt.subplots(figsize=(10, 5))
scope_draw_ranked_rates(scope_panel, scope_by_segment, f"{scope_leading_segment} bookings cancel most often ({scope_by_segment.loc[scope_leading_segment, 'rate']:.1%}); dashed line = overall {scope_base_rate:.1%}", scope_base_rate)
scope_panel.set_ylabel('Booking metric: Market segment')
scope_figure.text(0.01, -0.03, f'Grey: fewer than {scope_SMALL_GROUP_LIMIT} bookings, not interpreted. Arrivals 2015-2016.', fontsize=9)
scope_export_figure(scope_figure, 'market_channel_cancellation_profile.png')
scope_figure, scope_panels = scope_plt.subplots(1, 3, figsize=(17, 4.2))
for scope_panel, scope_name in zip(scope_panels, ['hotel', 'deposit_type', 'customer_type']):
    scope_draw_ranked_rates(scope_panel, scope_summaries[scope_name], f'by {scope_name}', scope_base_rate)
    scope_panel.set_ylabel('Booking metric: ')
scope_figure.suptitle(f'CancelScope evidence | Cancellation rate by hotel, deposit type and customer type (n = {len(scope_train):,}, 2015-2016; dashed line = overall {scope_base_rate:.1%})', fontsize=13)
scope_figure.tight_layout()
scope_export_figure(scope_figure, 'hotel_deposit_customer_rate_matrix.png')
scope_by_band = scope_summaries['lead_band']
scope_figure, scope_panel = scope_plt.subplots(figsize=(10, 5))
scope_columns = scope_panel.bar(scope_by_band.index.astype(str), scope_by_band['rate'], color=scope_BLUE)
scope_panel.bar_label(scope_columns, labels=[f'{scope_rate:.1%}\nn = {scope_count:,}' for scope_rate, scope_count in zip(scope_by_band['rate'], scope_by_band['n'])], padding=3, fontsize=9)
scope_panel.set_ylim(0, 1)
scope_panel.yaxis.set_major_formatter(scope_PERCENT_AXIS)
scope_panel.set_xlabel('Booking metric: Lead time band (days between booking and arrival)')
scope_panel.set_ylabel('Booking metric: Cancellation rate (% of bookings)')
scope_panel.set_title(f"CancelScope evidence | The cancellation rate rises from {scope_by_band['rate'].iloc[0]:.1%} (0-7 days) to {scope_by_band['rate'].iloc[-1]:.1%} (366+ days) | arrivals 2015-2016")
scope_export_figure(scope_figure, 'booking_window_cancellation_gradient.png')
scope_by_month = scope_group_cancellations(scope_train, ['hotel', 'arrival_date_month']).reset_index()
print('Cancellation rate by arrival month and hotel (rate in %):')
scope_print_rates(scope_by_month.set_index(['hotel', 'arrival_date_month']))
scope_figure, scope_panel = scope_plt.subplots(figsize=(11, 5))
for scope_hotel_name, scope_rows in scope_by_month.groupby('hotel'):
    scope_panel.plot(scope_rows['arrival_date_month'].astype(str).str[:3], scope_rows['rate'], marker='o', linewidth=2, color=scope_BY_HOTEL[scope_hotel_name], label=f"{scope_hotel_name} (n = {scope_rows['n'].sum():,})")
scope_panel.set_ylim(0, 0.6)
scope_panel.yaxis.set_major_formatter(scope_PERCENT_AXIS)
scope_panel.set_xlabel('Booking metric: Arrival month (calendar order)')
scope_panel.set_ylabel('Booking metric: Cancellation rate (% of bookings)')
scope_panel.set_title('CancelScope evidence | City Hotel cancels more than Resort Hotel in every arrival month\narrivals Jul 2015 - Dec 2016: January-June from 2016 only')
scope_panel.legend(frameon=False)
scope_export_figure(scope_figure, 'monthly_hotel_cancellation_comparison.png')
scope_city_by_month = scope_by_month[scope_by_month['hotel'] == 'City Hotel'].set_index('arrival_date_month')['rate']
scope_resort_by_month = scope_by_month[scope_by_month['hotel'] == 'Resort Hotel'].set_index('arrival_date_month')['rate']
print('City above Resort in every month:', bool((scope_city_by_month > scope_resort_by_month).all()))
scope_in_summer = scope_train['arrival_date_month'].isin(['June', 'July', 'August'])
scope_in_winter = scope_train['arrival_date_month'].isin(['December', 'January', 'February'])
print(f"Summer (Jun-Aug) rate {scope_train.loc[scope_in_summer, 'is_canceled'].mean():.2%} (n = {scope_in_summer.sum()}) | winter (Dec-Feb) rate {scope_train.loc[scope_in_winter, 'is_canceled'].mean():.2%} (n = {scope_in_winter.sum()})")
scope_FOCUS_DEPOSIT = 'Non Refund'
scope_is_focus = scope_train['deposit_type'] == scope_FOCUS_DEPOSIT
scope_is_cancelled = scope_train['is_canceled'] == 1
scope_rate_within_focus = scope_is_cancelled[scope_is_focus].mean()
scope_focus_within_cancelled = scope_is_focus[scope_is_cancelled].mean()
print(f'P(cancel | {scope_FOCUS_DEPOSIT}) = {scope_rate_within_focus:.2%} ({scope_is_cancelled[scope_is_focus].sum()} of {scope_is_focus.sum()} bookings)')
print(f'P({scope_FOCUS_DEPOSIT} | cancel) = {scope_focus_within_cancelled:.2%} ({scope_is_focus[scope_is_cancelled].sum()} of {scope_is_cancelled.sum()} cancellations)')
print(f'They differ because {scope_FOCUS_DEPOSIT} bookings are only {scope_is_focus.mean():.1%} of all bookings: almost all of them cancel, but most cancellations still come from the much larger No Deposit group.')
scope_by_deposit_band = scope_group_cancellations(scope_train, ['deposit_type', 'lead_band'])
print('Cancellation rate by lead-time band inside each deposit type (rate in %):')
scope_print_rates(scope_by_deposit_band)
print('Share of Non Refund bookings in each lead-time band:')
scope_focus_share = scope_train.groupby('lead_band', observed=True)['deposit_type'].apply(lambda scope_s: (scope_s == scope_FOCUS_DEPOSIT).mean())
print((scope_focus_share * 100).round(1).to_string(), '\n')
scope_no_deposit_rates = scope_by_deposit_band.loc['No Deposit', 'rate']
scope_overall_gap = scope_by_band.loc['181-365', 'rate'] - scope_by_band.loc['0-7', 'rate']
scope_inside_gap = scope_no_deposit_rates.loc['181-365'] - scope_no_deposit_rates.loc['0-7']
print(f'Gap 181-365 vs 0-7 days, all bookings: {scope_overall_gap * 100:.1f} pp | inside No Deposit: {scope_inside_gap * 100:.1f} pp')
print(f"366+ days: all bookings {scope_by_band.loc['366+', 'rate']:.1%} | inside No Deposit {scope_no_deposit_rates.loc['366+']:.1%}")
scope_gap_word = 'stays' if scope_inside_gap >= 0.8 * scope_overall_gap else 'shrinks' if scope_inside_gap > 0.05 else 'disappears'
print(f'Result: the lead-time association {scope_gap_word} inside No Deposit; deposit type is a likely confounder\n')
scope_figure, scope_panel = scope_plt.subplots(figsize=(11, 5.5))
scope_panel.plot(scope_BAND_NAMES, scope_by_band['rate'], color=scope_DARK, linestyle='--', marker='o', label=f'All bookings (n = {len(scope_train):,})')
for scope_deposit, scope_shade in scope_BY_DEPOSIT.items():
    scope_rows = scope_by_deposit_band.loc[scope_deposit].reindex(scope_BAND_NAMES)
    scope_big_enough = scope_rows['n'] >= scope_SMALL_GROUP_LIMIT
    scope_remark = '' if scope_big_enough.any() else f', every cell under {scope_SMALL_GROUP_LIMIT}: not drawn'
    scope_panel.plot(scope_np.array(scope_BAND_NAMES)[scope_big_enough], scope_rows.loc[scope_big_enough, 'rate'], color=scope_shade, marker='o', linewidth=2, label=f"{scope_deposit} (n = {int(scope_rows['n'].sum()):,}{scope_remark})")
scope_panel.set_ylim(0, 1.05)
scope_panel.yaxis.set_major_formatter(scope_PERCENT_AXIS)
scope_panel.set_xlabel('Booking metric: Lead time band (days between booking and arrival)')
scope_panel.set_ylabel('Booking metric: Cancellation rate (% of bookings)')
scope_panel.set_title(f'CancelScope evidence | Inside No Deposit bookings the lead-time gap {scope_gap_word}: {scope_overall_gap * 100:.1f} pp becomes {scope_inside_gap * 100:.1f} pp (181-365 vs 0-7 days)\nexploratory | cells under {scope_SMALL_GROUP_LIMIT} bookings not drawn')
scope_panel.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=2)
scope_export_figure(scope_figure, 'deposit_group_lead_time_effect.png')
scope_agent_bookings = scope_train[scope_train['market_segment'].isin(['Online TA', 'Offline TA/TO'])]
scope_by_agent_deposit = scope_group_cancellations(scope_agent_bookings, ['deposit_type', 'market_segment'])
print('Online TA vs Offline TA/TO, overall and inside each deposit type (rate in %):')
scope_print_rates(scope_group_cancellations(scope_agent_bookings, 'market_segment'))
scope_print_rates(scope_by_agent_deposit)
scope_online_share, scope_offline_share = ((scope_agent_bookings.loc[scope_agent_bookings['market_segment'] == scope_segment, 'deposit_type'] == scope_FOCUS_DEPOSIT).mean() for scope_segment in ('Online TA', 'Offline TA/TO'))
print('Non Refund share: Online TA', f'{scope_online_share:.2%}', '| Offline TA/TO', f'{scope_offline_share:.2%}')
print('\nSensitivity, lead-time bands without duplicate rows (rate in %):')
scope_print_rates(scope_group_cancellations(scope_train_distinct, 'lead_band'))
print('95% confidence intervals for the cancellation rate (Wald, checked with Wilson and exact):')
for scope_title, scope_rows in [('Overall', scope_train), ('City Hotel', scope_train[scope_train['hotel'] == 'City Hotel']), ('Resort Hotel', scope_train[scope_train['hotel'] == 'Resort Hotel'])]:
    scope_events, scope_total = (int(scope_rows['is_canceled'].sum()), len(scope_rows))
    scope_share, scope_low, scope_high = scope_wald_interval(scope_events, scope_total)
    scope_binomial = scope_stats.binomtest(scope_events, scope_total)
    scope_wilson = scope_binomial.proportion_ci(confidence_level=0.95, method='wilson')
    scope_exact = scope_binomial.proportion_ci(confidence_level=0.95, method='exact')
    print(f'  {scope_title}: {scope_share:.2%} (n = {scope_total}) Wald [{scope_low:.2%}, {scope_high:.2%}] | Wilson [{scope_wilson.low:.2%}, {scope_wilson.high:.2%}] | exact [{scope_exact.low:.2%}, {scope_exact.high:.2%}]')
scope_OUTCOME_GROUPS = [('cancelled', 1), ('not cancelled', 0)]
scope_lead_by_outcome = {scope_title: scope_train.loc[scope_train['is_canceled'] == scope_flag, 'lead_time'].to_numpy() for scope_title, scope_flag in scope_OUTCOME_GROUPS}
scope_resampled = {}
print(f'\nMedian lead time, percentile bootstrap ({scope_BOOTSTRAP_ROUNDS} resamples, seed {scope_MAIN_SEED}) and order-statistic check:')
for scope_title, scope_sample in scope_lead_by_outcome.items():
    scope_resampled[scope_title] = scope_resample_medians(scope_sample, scope_generator)
    scope_low, scope_high = scope_np.percentile(scope_resampled[scope_title], [2.5, 97.5])
    scope_rank_low, scope_rank_high = scope_rank_interval(scope_sample)
    print(f'  {scope_title}: median {scope_np.median(scope_sample):g} days (n = {len(scope_sample)}) | bootstrap 95% CI [{scope_low:g}, {scope_high:g}] | order-statistic CI [{scope_rank_low:g}, {scope_rank_high:g}]')
scope_median_gap = scope_resampled['cancelled'] - scope_resampled['not cancelled']
print(f'  difference in medians: bootstrap 95% CI [{scope_np.percentile(scope_median_gap, 2.5):g}, {scope_np.percentile(scope_median_gap, 97.5):g}] days')
scope_figure, scope_panels = scope_plt.subplots(1, 2, figsize=(13, 4.3))
for scope_panel, scope_title, scope_shade in zip(scope_panels, ['cancelled', 'not cancelled'], [scope_ORANGE, scope_BLUE]):
    scope_medians = scope_resampled[scope_title]
    scope_low, scope_high = scope_np.percentile(scope_medians, [2.5, 97.5])
    scope_panel.hist(scope_medians, bins=scope_np.arange(scope_medians.min() - 0.5, scope_medians.max() + 1.5), color=scope_shade)
    for scope_bound in (scope_low, scope_high):
        scope_panel.axvline(scope_bound, color=scope_DARK, linestyle='--')
    scope_panel.set_title(f'CancelScope evidence | {scope_title.capitalize()}: 95% CI {scope_low:g} to {scope_high:g} days (n = {len(scope_lead_by_outcome[scope_title]):,})')
    scope_panel.set_xlabel('Booking metric: Bootstrap median lead time (days)')
    scope_panel.set_ylabel(f'Booking metric: Resamples (of {scope_BOOTSTRAP_ROUNDS})')
scope_figure.suptitle(f"CancelScope evidence | Cancelled bookings were made much further ahead: median {scope_np.median(scope_lead_by_outcome['cancelled']):g} vs {scope_np.median(scope_lead_by_outcome['not cancelled']):g} days (seed {scope_MAIN_SEED}) | exploratory", fontsize=13)
scope_figure.tight_layout()
scope_export_figure(scope_figure, 'lead_time_bootstrap_comparison.png')
print('TEST 1: Online TA vs Offline TA/TO (written before running)')
print('  H0: the two segments have the same cancellation rate')
print('  H1: the rates differ')
print(f'  two-sided, alpha = {scope_SIGNIFICANCE}')
scope_online_flags = scope_train.loc[scope_train['market_segment'] == 'Online TA', 'is_canceled'].to_numpy()
scope_offline_flags = scope_train.loc[scope_train['market_segment'] == 'Offline TA/TO', 'is_canceled'].to_numpy()
scope_online_events, scope_online_total = (scope_online_flags.sum(), len(scope_online_flags))
scope_offline_events, scope_offline_total = (scope_offline_flags.sum(), len(scope_offline_flags))
scope_z_agents, scope_p_agents = scope_z_test(scope_online_events, scope_online_total, scope_offline_events, scope_offline_total)
scope_agent_gap, scope_agent_low, scope_agent_high = scope_gap_interval(scope_online_events, scope_online_total, scope_offline_events, scope_offline_total)
scope_chi_square_pair, scope_p_pair, scope_, scope_ = scope_stats.chi2_contingency([[scope_online_events, scope_online_total - scope_online_events], [scope_offline_events, scope_offline_total - scope_offline_events]], correction=False)
print(f'  Online TA {scope_online_events / scope_online_total:.2%} (n = {scope_online_total}) vs Offline TA/TO {scope_offline_events / scope_offline_total:.2%} (n = {scope_offline_total})')
print(f'  z = {scope_z_agents:.3f}, p = {scope_p_agents:.4f} | difference {scope_agent_gap * 100:.2f} pp, 95% CI [{scope_agent_low * 100:.2f}, {scope_agent_high * 100:.2f}] pp')
print(f'  2x2 chi-square (correction=False) = {scope_chi_square_pair:.3f}, p = {scope_p_pair:.4f} | z squared = {scope_z_agents ** 2:.3f}')
assert scope_np.isclose(scope_chi_square_pair, scope_z_agents ** 2) and scope_np.isclose(scope_p_pair, scope_p_agents)
scope_p_shuffled = scope_shuffle_p_value(scope_online_flags, scope_offline_flags, scope_generator)
print(f'  permutation test ({scope_SHUFFLE_ROUNDS} shuffles, seed {scope_MAIN_SEED}): p = {scope_p_shuffled:.4f} vs SciPy/z-test p = {scope_p_agents:.4f}')
print(f"  decision at alpha {scope_SIGNIFICANCE}: {('reject H0' if scope_p_agents < scope_SIGNIFICANCE else 'do not reject H0')}")
scope_nd_web = scope_by_agent_deposit.loc['No Deposit', 'Online TA']
scope_nd_shop = scope_by_agent_deposit.loc['No Deposit', 'Offline TA/TO']
scope_nd_gap, scope_nd_low, scope_nd_high = scope_gap_interval(scope_nd_web['cancelled'], scope_nd_web['n'], scope_nd_shop['cancelled'], scope_nd_shop['n'])
print(f"  inside No Deposit: Online TA {scope_nd_web['rate']:.2%} (n = {scope_nd_web['n']}) vs Offline TA/TO {scope_nd_shop['rate']:.2%} (n = {scope_nd_shop['n']}) = {scope_nd_gap * 100:.2f} pp, 95% CI [{scope_nd_low * 100:.2f}, {scope_nd_high * 100:.2f}] pp")
scope_figure, scope_panel = scope_plt.subplots(figsize=(10, 4.5))
scope_comparisons = [('All deposit types', scope_online_events / scope_online_total, scope_online_total, scope_offline_events / scope_offline_total, scope_offline_total), ('No Deposit only', scope_nd_web['rate'], scope_nd_web['n'], scope_nd_shop['rate'], scope_nd_shop['n'])]
scope_positions = scope_np.arange(len(scope_comparisons))
for scope_shift, (scope_segment, scope_slot, scope_shade) in zip([-0.2, 0.2], [('Online TA', 1, scope_BLUE), ('Offline TA/TO', 3, scope_ORANGE)]):
    scope_drawn = scope_panel.barh(scope_positions + scope_shift, [scope_row[scope_slot] for scope_row in scope_comparisons], height=0.38, color=scope_shade, label=scope_segment)
    scope_panel.bar_label(scope_drawn, labels=[f'{scope_row[scope_slot]:.1%}  (n = {scope_row[scope_slot + 1]:,})' for scope_row in scope_comparisons], padding=4, fontsize=9)
scope_panel.set_yticks(scope_positions, [scope_row[0] for scope_row in scope_comparisons])
scope_panel.invert_yaxis()
scope_panel.set_xlim(0, 0.55)
scope_panel.xaxis.set_major_formatter(scope_PERCENT_AXIS)
scope_panel.set_xlabel('Booking metric: Cancellation rate (% of bookings)')
scope_panel.set_title(f'CancelScope evidence | Online and offline agent bookings cancel alike overall ({scope_agent_gap * 100:+.2f} pp, p = {scope_p_agents:.3f}),\nbut differ by {scope_nd_gap * 100:.1f} pp inside No Deposit bookings | exploratory')
scope_panel.legend(frameon=False, loc='lower right')
scope_export_figure(scope_figure, 'agent_channel_deposit_comparison.png')
print('\nTEST 2: market_segment and is_canceled (written before running)')
print('  H0: cancellation is independent of market segment')
print('  H1: the cancellation rate depends on market segment')
print(f'  chi-square test of independence on counts, alpha = {scope_SIGNIFICANCE}; segments under {scope_SMALL_GROUP_LIMIT} bookings left out')
scope_usable = scope_by_segment[~scope_by_segment['small']].index
scope_contingency = scope_pd.crosstab(scope_train.loc[scope_train['market_segment'].isin(scope_usable), 'market_segment'], scope_train['is_canceled'])
scope_chi_square, scope_p_segments, scope_freedom, scope_expected_counts = scope_stats.chi2_contingency(scope_contingency)
scope_cramers_v = scope_np.sqrt(scope_chi_square / (scope_contingency.to_numpy().sum() * (min(scope_contingency.shape) - 1)))
print(scope_contingency.to_string())
scope_p_label = '< 1e-300 (SciPy returns 0.0)' if scope_p_segments == 0 else f'= {scope_p_segments:.3g}'
print(f"  chi-square = {scope_chi_square:.1f}, dof = {scope_freedom}, p {scope_p_label}, Cramer's V = {scope_cramers_v:.3f}")
print(f'  smallest expected count = {scope_expected_counts.min():.1f} (all at least 5: {bool((scope_expected_counts >= 5).all())})')
scope_top = scope_by_segment.loc[scope_by_segment.loc[scope_usable, 'rate'].idxmax()]
scope_bottom = scope_by_segment.loc[scope_by_segment.loc[scope_usable, 'rate'].idxmin()]
scope_spread_gap, scope_spread_low, scope_spread_high = scope_gap_interval(scope_top['cancelled'], scope_top['n'], scope_bottom['cancelled'], scope_bottom['n'])
scope_top_name = scope_by_segment.loc[scope_usable, 'rate'].idxmax()
scope_bottom_name = scope_by_segment.loc[scope_usable, 'rate'].idxmin()
print(f"  effect size: {scope_top_name} {scope_by_segment.loc[scope_top_name, 'rate']:.2%} (n = {scope_by_segment.loc[scope_top_name, 'n']}) vs {scope_bottom_name} {scope_by_segment.loc[scope_bottom_name, 'rate']:.2%} (n = {scope_by_segment.loc[scope_bottom_name, 'n']}) = {scope_spread_gap * 100:.1f} pp, 95% CI [{scope_spread_low * 100:.1f}, {scope_spread_high * 100:.1f}] pp")
print(f"  decision at alpha {scope_SIGNIFICANCE}: {('reject H0' if scope_p_segments < scope_SIGNIFICANCE else 'do not reject H0')}")
scope_strict_level = scope_SIGNIFICANCE / 3
scope_unchanged = all(((scope_p < scope_SIGNIFICANCE) == (scope_p < scope_strict_level) for scope_p in (scope_p_agents, scope_p_segments)))
print(f"\nThree planned tests: with Bonferroni alpha {scope_strict_level:.4f} the decisions are {('the same' if scope_unchanged else 'different')}")
scope_HOLDOUT_PLAN = {'hypothesis': 'Among No Deposit bookings arriving January to August, bookings made more than 90 days ahead cancel at a higher rate than bookings made 0-30 days ahead', 'H0': 'rate(more than 90 days) - rate(0-30 days) <= 0', 'H1': 'rate(more than 90 days) - rate(0-30 days) > 0', 'test': 'one-sided two-proportion z-test', 'alpha': 0.05, 'min_effect_pp': 5}
print('HOLDOUT HYPOTHESIS (written before 2017 is used)')
for scope_field, scope_text in scope_HOLDOUT_PLAN.items():
    print(f'  {scope_field}: {scope_text}')
print(f"  label VALIDATED only if p < {scope_HOLDOUT_PLAN['alpha']} and the difference is at least {scope_HOLDOUT_PLAN['min_effect_pp']} pp")
scope_FIRST_EIGHT_MONTHS = scope_month_order[:8]

def scope_split_by_lead(scope_frame):
    """Outcomes of early and late No Deposit bookings, January to August."""
    scope_chosen = scope_frame[(scope_frame['deposit_type'] == 'No Deposit') & scope_frame['arrival_date_month'].isin(scope_FIRST_EIGHT_MONTHS)]
    return (scope_chosen.loc[scope_chosen['lead_time'] > 90, 'is_canceled'], scope_chosen.loc[scope_chosen['lead_time'] <= 30, 'is_canceled'])
scope_early_2016, scope_late_2016 = scope_split_by_lead(scope_train[scope_train['arrival_date_year'] == 2016])
scope_gap_2016, scope_, scope_ = scope_gap_interval(scope_early_2016.sum(), len(scope_early_2016), scope_late_2016.sum(), len(scope_late_2016))
print(f'\nExploration, same months of 2016: more than 90 days {scope_early_2016.mean():.2%} (n = {len(scope_early_2016)}) | 0-30 days {scope_late_2016.mean():.2%} (n = {len(scope_late_2016)}) | difference {scope_gap_2016 * 100:.2f} pp')
scope_test_set = scope_clean[scope_clean['arrival_date_year'] == 2017]
print(f"\nHoldout: {len(scope_test_set)} bookings arriving in 2017, months: {scope_test_set['arrival_date_month'].unique().tolist()}")
scope_early_2017, scope_late_2017 = scope_split_by_lead(scope_test_set)
scope_z_holdout, scope_p_holdout = scope_z_test(scope_early_2017.sum(), len(scope_early_2017), scope_late_2017.sum(), len(scope_late_2017), scope_alternative='greater')
scope_gap_2017, scope_low_2017, scope_high_2017 = scope_gap_interval(scope_early_2017.sum(), len(scope_early_2017), scope_late_2017.sum(), len(scope_late_2017))
print(f'2017: more than 90 days {scope_early_2017.mean():.2%} (n = {len(scope_early_2017)}) | 0-30 days {scope_late_2017.mean():.2%} (n = {len(scope_late_2017)})')
print(f'z = {scope_z_holdout:.2f}, one-sided p = {scope_p_holdout:.3g} | difference {scope_gap_2017 * 100:.2f} pp, 95% CI [{scope_low_2017 * 100:.2f}, {scope_high_2017 * 100:.2f}] pp')
scope_passed = scope_p_holdout < scope_HOLDOUT_PLAN['alpha'] and scope_gap_2017 * 100 >= scope_HOLDOUT_PLAN['min_effect_pp']
scope_holdout_verdict = 'VALIDATED' if scope_passed else 'EXPLORATORY'
print('Label:', scope_holdout_verdict)
scope_figure, scope_panel = scope_plt.subplots(figsize=(9, 5))
scope_slots = scope_np.arange(2)
for scope_shift, (scope_title, scope_early, scope_late, scope_shade) in zip([-0.2, 0.2], [('2016 (exploration)', scope_early_2016, scope_late_2016, scope_PALE_BLUE), ('2017 (holdout)', scope_early_2017, scope_late_2017, scope_BLUE)]):
    scope_columns = scope_panel.bar(scope_slots + scope_shift, [scope_late.mean(), scope_early.mean()], width=0.38, color=scope_shade, label=scope_title)
    scope_panel.bar_label(scope_columns, labels=[f'{scope_late.mean():.1%}\nn = {len(scope_late):,}', f'{scope_early.mean():.1%}\nn = {len(scope_early):,}'], padding=3, fontsize=9)
scope_panel.set_xticks(scope_slots, ['Booked 0-30 days ahead', 'Booked more than 90 days ahead'])
scope_panel.set_ylim(0, 0.5)
scope_panel.yaxis.set_major_formatter(scope_PERCENT_AXIS)
scope_panel.set_ylabel('Booking metric: Cancellation rate (% of bookings)')
scope_panel.set_xlabel('Booking metric: No Deposit bookings arriving January-August')
scope_panel.set_title(f'The lead-time gap holds on 2017 arrivals: +{scope_gap_2017 * 100:.1f} pp (2016: +{scope_gap_2016 * 100:.1f} pp) | {scope_holdout_verdict}' if scope_gap_2017 > 0 else f'The lead-time gap does not hold on 2017 arrivals | {scope_holdout_verdict}')
scope_panel.legend(frameon=False)
scope_export_figure(scope_figure, 'temporal_holdout_validation.png')
scope_second_generator = scope_np.random.default_rng(scope_CHECK_SEED)
print(f'Seed check with seed {scope_CHECK_SEED}:')
for scope_title, scope_sample in scope_lead_by_outcome.items():
    scope_low, scope_high = scope_np.percentile(scope_resample_medians(scope_sample, scope_second_generator), [2.5, 97.5])
    print(f'  bootstrap median lead time, {scope_title}: 95% CI [{scope_low:g}, {scope_high:g}]')
scope_p_shuffled_again = scope_shuffle_p_value(scope_online_flags, scope_offline_flags, scope_second_generator)
print(f'  permutation p = {scope_p_shuffled_again:.4f} (seed {scope_MAIN_SEED}: {scope_p_shuffled:.4f})')
print('  conclusions unchanged:', (scope_p_shuffled_again < scope_SIGNIFICANCE) == (scope_p_shuffled < scope_SIGNIFICANCE))
scope_raw_train = scope_raw[scope_raw['arrival_date_year'] <= 2016]
scope_column_list = '\n'.join((f'{scope_name}: {scope_kind}' for scope_name, scope_kind in scope_raw_train.dtypes.astype(str).items()))
scope_number_stats = scope_raw_train.describe().T.round(2).to_string()
scope_text_stats = scope_raw_train.select_dtypes(exclude='number').describe().T.to_string()
scope_ai_prompt = f'I am exploring a public dataset of hotel bookings (two hotels in Portugal, arrivals July 2015 to December 2016). One row is one booking. The outcome is is_canceled (1 = cancelled or no-show, 0 = not cancelled). Use only the columns listed below; do not assume any other column exists.\n\nColumns and types:\n{scope_column_list}\n\nSummary of numeric columns (describe()):\n{scope_number_stats}\n\nSummary of text columns (describe()):\n{scope_text_stats}\n\nSuggest 5 hypotheses about which kinds of bookings cancel more often. For each one give the exact column names it needs and one chart that would check it.'
print('AI PROMPT (schema and summary statistics only, no rows):')
print(scope_ai_prompt)
print('\nThe reply is saved in ai_log.md. Checking each suggestion against the 2015-2016 data:')
scope_SUGGESTION_COLUMNS = {'S1': ['lead_time'], 'S2': ['deposit_type'], 'S3': ['previous_cancellations', 'is_repeated_guest'], 'S4': ['total_of_special_requests', 'required_car_parking_spaces'], 'S5': ['hotel', 'market_segment']}
scope_column_checks = {}
for scope_code, scope_wanted in scope_SUGGESTION_COLUMNS.items():
    scope_absent = [scope_name for scope_name in scope_wanted if scope_name not in scope_raw.columns]
    scope_leaked = [scope_name for scope_name in scope_wanted if scope_name in scope_OUTCOME_COLUMNS]
    scope_column_checks[scope_code] = 'pass' if not scope_absent and (not scope_leaked) else f"fail: {', '.join(scope_absent + scope_leaked)} {('missing' if scope_absent else 'excluded as leakage')}"
    print(f'  {scope_code} check 1: {scope_column_checks[scope_code]}')
scope_by_deposit = scope_summaries['deposit_type']
scope_has_history = scope_train['previous_cancellations'] > 0
scope_history = scope_train.groupby(scope_has_history)['is_canceled'].agg(['count', 'mean'])
scope_history_nd = scope_train[scope_train['deposit_type'] == 'No Deposit'].groupby(scope_has_history)['is_canceled'].agg(['count', 'mean'])
scope_returning = scope_train.groupby('is_repeated_guest')['is_canceled'].agg(['count', 'mean'])
scope_history_focus_share = (scope_train.loc[scope_has_history, 'deposit_type'] == scope_FOCUS_DEPOSIT).mean()
print(f"  S3: previous cancellations > 0 {scope_history.loc[True, 'mean']:.2%} (n = {scope_history.loc[True, 'count']}) vs none {scope_history.loc[False, 'mean']:.2%} (n = {scope_history.loc[False, 'count']}); share Non Refund {scope_history_focus_share:.1%}; inside No Deposit {scope_history_nd.loc[True, 'mean']:.2%} (n = {scope_history_nd.loc[True, 'count']}) vs {scope_history_nd.loc[False, 'mean']:.2%} (n = {scope_history_nd.loc[False, 'count']})")
print(f"  S3: repeated guests {scope_returning.loc[1, 'mean']:.2%} (n = {scope_returning.loc[1, 'count']}) vs first-time {scope_returning.loc[0, 'mean']:.2%} (n = {scope_returning.loc[0, 'count']})")
scope_has_parking = scope_raw_train['required_car_parking_spaces'] > 0
print(f"  S4: bookings with a parking space {scope_has_parking.sum()}, cancelled {scope_raw_train.loc[scope_has_parking, 'is_canceled'].sum()}")
scope_by_hotel = scope_summaries['hotel']
print('  S5: Online TA vs Direct inside each hotel (rate in %):')
scope_print_rates(scope_group_cancellations(scope_train[scope_train['market_segment'].isin(['Online TA', 'Direct'])], ['hotel', 'market_segment']))
scope_findings = scope_pd.DataFrame([{'id': 'S1', 'ai_claim': 'Bookings made further in advance cancel more often', 'check_columns': scope_column_checks['S1'], 'check_numbers': 'pass: the rate rises in every band up to 366+ days; all bands have 100+ bookings', 'check_wording': 'pass: states an association only', 'evidence': f"0-7 days {scope_by_band.loc['0-7', 'rate']:.2%} (n = {scope_by_band.loc['0-7', 'n']}) to 366+ days {scope_by_band.loc['366+', 'rate']:.2%} (n = {scope_by_band.loc['366+', 'n']}); inside No Deposit the 181-365 vs 0-7 gap shrinks from {scope_overall_gap * 100:.1f} to {scope_inside_gap * 100:.1f} pp; 2017 holdout: +{scope_gap_2017 * 100:.2f} pp (n = {len(scope_early_2017) + len(scope_late_2017)}), {scope_holdout_verdict}", 'verdict': 'supported'}, {'id': 'S2', 'ai_claim': 'Bookings without a deposit cancel more often than bookings with a deposit', 'check_columns': scope_column_checks['S2'], 'check_numbers': 'fail: Non Refund bookings cancel far more often, not less; only the small Refundable group is lower', 'check_wording': 'fail: the reason given (a deposit commits the guest) is not checked by the data', 'evidence': f"No Deposit {scope_by_deposit.loc['No Deposit', 'rate']:.2%} (n = {scope_by_deposit.loc['No Deposit', 'n']}), Non Refund {scope_by_deposit.loc['Non Refund', 'rate']:.2%} (n = {scope_by_deposit.loc['Non Refund', 'n']}), Refundable {scope_by_deposit.loc['Refundable', 'rate']:.2%} (n = {scope_by_deposit.loc['Refundable', 'n']})", 'verdict': 'rejected'}, {'id': 'S3', 'ai_claim': 'Guests with previous cancellations cancel again more often; repeat guests cancel less often', 'check_columns': scope_column_checks['S3'], 'check_numbers': 'pass with a caveat: both gaps are large, but most bookings with previous cancellations are Non Refund', 'check_wording': "reworded: 'guests' to 'bookings' because there is no guest ID to follow a person", 'evidence': f"previous cancellations > 0: {scope_history.loc[True, 'mean']:.2%} (n = {scope_history.loc[True, 'count']}) vs none {scope_history.loc[False, 'mean']:.2%} (n = {scope_history.loc[False, 'count']}); {scope_history_focus_share:.1%} of them are Non Refund; inside No Deposit {scope_history_nd.loc[True, 'mean']:.2%} (n = {scope_history_nd.loc[True, 'count']}) vs {scope_history_nd.loc[False, 'mean']:.2%} (n = {scope_history_nd.loc[False, 'count']}); repeated guests {scope_returning.loc[1, 'mean']:.2%} (n = {scope_returning.loc[1, 'count']}) vs {scope_returning.loc[0, 'mean']:.2%} (n = {scope_returning.loc[0, 'count']})", 'verdict': 'exploratory'}, {'id': 'S4', 'ai_claim': 'Guests who make special requests or need parking cancel less often, because they are committed', 'check_columns': scope_column_checks['S4'], 'check_numbers': 'not tested: the columns are recorded up to arrival, so they partly record the outcome', 'check_wording': "fail: 'because they are committed' is a causal reason the data cannot show", 'evidence': f"{scope_has_parking.sum()} bookings in 2015-2016 have a parking space and {scope_raw_train.loc[scope_has_parking, 'is_canceled'].sum()} of them are cancelled (n = {len(scope_raw_train)}), which shows the column is filled in at arrival", 'verdict': 'rejected'}, {'id': 'S5', 'ai_claim': 'City Hotel and Online TA bookings cancel more than Resort Hotel and Direct bookings', 'check_columns': scope_column_checks['S5'], 'check_numbers': 'pass: both gaps hold, also inside each hotel for Online TA vs Direct', 'check_wording': 'pass: states an association only', 'evidence': f"City {scope_by_hotel.loc['City Hotel', 'rate']:.2%} (n = {scope_by_hotel.loc['City Hotel', 'n']}) vs Resort {scope_by_hotel.loc['Resort Hotel', 'rate']:.2%} (n = {scope_by_hotel.loc['Resort Hotel', 'n']}); Online TA {scope_by_segment.loc['Online TA', 'rate']:.2%} (n = {scope_by_segment.loc['Online TA', 'n']}) vs Direct {scope_by_segment.loc['Direct', 'rate']:.2%} (n = {scope_by_segment.loc['Direct', 'n']})", 'verdict': 'supported'}])
assert scope_findings['evidence'].str.contains('n = ').all()
assert scope_findings['verdict'].isin(['supported', 'exploratory', 'not supported', 'rejected']).all()
scope_findings.to_csv(scope_PROJECT_DIR / 'analysis_evidence_register.csv', index=False)
print('saved analysis_evidence_register.csv | verdicts:', scope_findings['verdict'].value_counts().to_dict())
with scope_pd.option_context('display.max_colwidth', None):
    print(scope_findings[['id', 'evidence', 'verdict']].to_string(index=False))
scope_hotel_bands = scope_group_cancellations(scope_train, ['hotel', 'lead_band']).reset_index()
scope_hotel_bands['rate_pct'] = (scope_hotel_bands['rate'] * 100).round(2)
scope_web_chart = scope_px.bar(scope_hotel_bands, x='lead_band', y='rate_pct', color='hotel', barmode='group', color_discrete_map=scope_BY_HOTEL, hover_data={'n': ':,', 'cancelled': ':,', 'rate_pct': ':.2f'}, labels={'lead_band': 'Lead time band (days between booking and arrival)', 'rate_pct': 'Cancellation rate (% of bookings)', 'hotel': 'Hotel', 'n': 'Bookings (n)', 'cancelled': 'Cancelled'}, title=f'Exploratory: cancellation rate by lead-time band and hotel, arrivals 2015-2016 (n = {len(scope_train):,})')
scope_web_chart.update_yaxes(range=[0, 100])
scope_web_chart_path = scope_PLOT_DIR / 'interactive_booking_window_dashboard.html'
scope_web_chart.write_html(scope_web_chart_path, div_id='cancel-rate-by-lead-band')
assert 'exploratory' in scope_web_chart_path.read_text(encoding='utf-8').lower()
print('saved', scope_web_chart_path.relative_to(scope_PROJECT_DIR))
scope_outcome_counts = scope_train['is_canceled'].value_counts()
scope_manual_rate = scope_outcome_counts[1] / scope_outcome_counts.sum()
print(f'Definition check: {scope_outcome_counts[1]} / {scope_outcome_counts.sum()} = {scope_manual_rate:.4%}')
assert scope_np.isclose(scope_manual_rate, scope_base_rate)
scope_columns_in_use = set(scope_train.columns) | set(scope_test_set.columns)
assert not scope_columns_in_use & set(scope_OUTCOME_COLUMNS), 'a leakage column is still in the analysis data'
print('Leakage check: none of the excluded columns is in the analysis data')
scope_image_names = sorted((scope_path.name for scope_path in scope_PLOT_DIR.glob('*.png')))
print(f'PNG figures: {len(scope_image_names)} -> {scope_image_names}')
assert len(scope_image_names) >= 6
scope_report_file = scope_PROJECT_DIR / 'EDA_REPORT.md'

if scope_report_file.exists():

    # Match the report's previous figure names to the newly generated files.
    scope_figure_renames = {
        'fig1_cancel_rate_by_market_segment.png':
            'market_channel_cancellation_profile.png',

        'fig2_cancel_rate_by_arrival_month.png':
            'monthly_hotel_cancellation_comparison.png',

        'fig3_lead_time_hist_box.png':
            'booking_lead_time_distribution.png',

        'fig4_lead_time_by_deposit_type.png':
            'deposit_group_lead_time_effect.png',

        'fig5_cancel_rate_by_lead_time_band.png':
            'booking_window_cancellation_gradient.png',

        'fig6_cancel_rate_by_hotel_deposit_customer.png':
            'hotel_deposit_customer_rate_matrix.png',

        'fig7_booking_counts_by_category.png':
            'booking_mix_category_overview.png',

        'fig8_adr_hist_box.png':
            'daily_rate_distribution_diagnostics.png',

        'fig9_bootstrap_median_lead_time.png':
            'lead_time_bootstrap_comparison.png',

        'fig10_holdout_2016_vs_2017.png':
            'temporal_holdout_validation.png',

        'fig11_online_vs_offline_by_deposit.png':
            'agent_channel_deposit_comparison.png',

        'cancel_rate_by_lead_band_and_hotel_exploratory.html':
            'interactive_booking_window_dashboard.html',
    }

    # Preserve the original report before changing its references.
    scope_report_backup = scope_PROJECT_DIR / 'EDA_REPORT_backup.md'

    scope_report_text = scope_report_file.read_text(encoding='utf-8')

    if not scope_report_backup.exists():
        scope_report_backup.write_text(
            scope_report_text,
            encoding='utf-8'
        )

    # Update outdated figure references.
    for scope_old_name, scope_new_name in scope_figure_renames.items():
        scope_report_text = scope_report_text.replace(
            scope_old_name,
            scope_new_name
        )

    scope_report_file.write_text(
        scope_report_text,
        encoding='utf-8'
    )

    # Validate all figure references again.
    scope_links = sorted(set(
        scope_re.findall(
            r'figures/[\w\-]+\.(?:png|html)',
            scope_report_text
        )
    ))

    scope_broken = [
        scope_link
        for scope_link in scope_links
        if not (scope_PROJECT_DIR / scope_link).exists()
    ]

    print(
        'Figures linked in EDA_REPORT.md:',
        len(scope_links),
        '| missing:',
        scope_broken or 'none'
    )

    if scope_broken:
        print('\nBroken figure references:')
        for scope_link in scope_broken:
            print(' -', scope_link)

        raise RuntimeError(
            'Report validation failed: some figure files do not exist.'
        )

    print('Report reference validation: PASSED')

else:
    print('EDA_REPORT.md not found; report reference check skipped.')
print(f'Total run time: {scope_time.perf_counter() - scope_started_at:.1f} s')
