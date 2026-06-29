"""
TTM股息率计算 - 共享模块
窗口前推法：动态计算过去12个月的滚动分红总额。

日报系统和回测系统共用此模块。

核心算法：
1. TTM窗口 = 最新4个连续报告期 [一季报, 中报, 三季报, 年报]
2. 从最新已公告分红的报告期开始，取往前连续4个报告期构成窗口
3. 对窗口最新报告期判断：年报直接合法；非年报对比上年同期分红状态，
   状态一致则合法，不一致则窗口前推一个报告期再判断
4. 窗口内4个报告期的分红合计即为TTM分红分子
5. 动态股息率 = TTM分红 / 当前股价
"""

import re
import pandas as pd
from datetime import date

# 报告期列表（按时间顺序，索引0=最早）
PERIOD_SLOTS = ['一季报', '中报', '三季报', '年报']


def _get_period_amount(periods_list, period_name):
    """从某年份的分红记录中提取指定报告期的分红额，无分红返回0"""
    for p in periods_list:
        if p['period'] == period_name:
            return p['amount']
    return 0


def _has_period_dividend(periods_list, period_name):
    """某年份的指定报告期是否有分红（非0）"""
    return _get_period_amount(periods_list, period_name) > 0


def _get_latest_announced_slot(years_data):
    """
    获取数据中最新的已公告分红的报告期。
    返回 (年份, slot_index) 或 None。slot_index 为 PERIOD_SLOTS 中的索引（0=一季报,3=年报）

    从最新年份开始找，如果最新年份无分红，回退到上一年。
    """
    if not years_data:
        return None
    years = sorted(years_data.keys(), reverse=True)
    for yr in years:
        periods = years_data.get(yr, [])
        if not periods:
            continue
        latest_slot = None
        latest_idx = -1
        for p in periods:
            if p['period'] in PERIOD_SLOTS:
                idx = PERIOD_SLOTS.index(p['period'])
                if idx > latest_idx:
                    latest_idx = idx
                    latest_slot = p['period']
        if latest_slot is not None:
            return yr, latest_idx
    return None


def calc_ttm_dividend(years_data):
    """
    动态股息率（TTM）的分红分子。

    算法（窗口前推法）：
    1. 确定最新已公告分红的报告期作为窗口的"最新端"
    2. 从该报告期开始，取往前连续4个报告期构成TTM窗口
       （跨越自然年边界时自动从上一年取，如24中报→24Q1→23年报→23Q3）
    3. 对窗口的最新报告期（非年报时）判断合法性：
       - 是年报 → 直接合法
       - 非年报 → 对比上一年同期分红状态：
         - 一致（都有或都无）→ 合法
         - 不一致 → 窗口整体前推一个报告期，再判断
    4. 循环直到合法，计算窗口内4个报告期分红合计

    years_data: {自然年: [{period, amount}, ...]} 只存有分红的记录
    """
    if not years_data:
        return 0

    # 找到最新已公告分红的报告期位置
    latest = _get_latest_announced_slot(years_data)
    if latest is None:
        return 0
    anchor_yr, anchor_slot_idx = latest

    # 从anchor开始，最多允许前推8个位置（2年），确保不会越界
    max_shifts = 8
    shift = 0

    while shift <= max_shifts:
        # 当前shift下，窗口最新端的绝对位置
        # anchor在 slot_idx，shift后变成 slot_idx - shift
        current_slot_idx = anchor_slot_idx - shift
        current_yr = anchor_yr

        # 跨越年份边界：slot_idx < 0 时回退到上一年
        while current_slot_idx < 0:
            current_slot_idx += 4
            current_yr -= 1

        slot_name = PERIOD_SLOTS[current_slot_idx]
        prev_yr = current_yr - 1

        # 年报直接合法
        if slot_name == '年报':
            break

        # 非年报：对比上一年同期
        cur_has = _has_period_dividend(years_data.get(current_yr, []), slot_name)
        prev_has = _has_period_dividend(years_data.get(prev_yr, []), slot_name)

        if cur_has == prev_has:
            # 状态一致，合法
            break
        # 状态不一致，窗口前推
        shift += 1
    else:
        shift = max_shifts

    # 计算最终的窗口最新端位置
    window_latest_slot_idx = anchor_slot_idx - shift
    window_latest_yr = anchor_yr
    while window_latest_slot_idx < 0:
        window_latest_slot_idx += 4
        window_latest_yr -= 1

    # 从窗口最新端往前取4个报告期的分红合计
    total = 0
    for i in range(4):
        slot_idx = window_latest_slot_idx - i
        yr = window_latest_yr
        while slot_idx < 0:
            slot_idx += 4
            yr -= 1
        slot_name = PERIOD_SLOTS[slot_idx]
        total += _get_period_amount(years_data.get(yr, []), slot_name)

    return total


def calc_prev_year_div(years_data):
    """计算上一年度的TTM分红（用于同比），同样用窗口前推法"""
    if not years_data:
        return 0
    years = sorted(years_data.keys(), reverse=True)
    if len(years) < 2:
        return 0
    # 模拟"去年此时"：去掉最新年份，用剩余数据计算TTM
    prev_years_data = {yr: data for yr, data in years_data.items() if yr != years[0]}
    return calc_ttm_dividend(prev_years_data)


def _parse_report_period(report_time):
    """
    从 cninfo 的'报告时间'字段解析出 period 名称。
    返回 period 名称（如 '年报', '三季报', '半年报'）或 None。

    示例输入: '2024年报', '2024三季报', '2020半年报', '2024一季报'
    """
    if not report_time or pd.isna(report_time):
        return None
    s = str(report_time).strip()
    # 去掉年份前缀，提取报告期名称
    m = re.match(r'^\d{4}(.+)$', s)
    if m:
        period = m.group(1)
        # 标准化：半年报 → 中报
        if period == '半年报':
            period = '中报'
        if period in PERIOD_SLOTS:
            return period
    return None


def _classify_period(div_type, report_time, announce_date):
    """
    根据 cninfo 的 分红类型 + 报告时间 + 公告日期 推断报告期。

    规则优先级：
    1. 报告时间 字段存在且可解析 → 直接用
    2. 分红类型直接映射：年度分红→年报, 中期分红→中报, 季度分红→按公告日期推断
    3. 特别分红 → 按公告日期推断季度

    Returns:
        (period_name, year) 或 (None, None)
    """
    # 优先用报告时间
    period = _parse_report_period(report_time)
    if period:
        # 从报告时间提取年份
        if report_time and not pd.isna(report_time):
            m = re.match(r'^(\d{4})', str(report_time))
            if m:
                year = int(m.group(1))
                return period, year
        # 有period但没有年份，用公告日期推断
        if announce_date and not pd.isna(announce_date):
            ad = pd.Timestamp(announce_date)
            # 年报一般在次年6-7月公告
            if period == '年报':
                year = ad.year - 1 if ad.month <= 8 else ad.year
                return period, year
            else:
                return period, ad.year
        return period, None

    # 回退到分红类型
    if div_type == '年度分红':
        # 年报分红通常在次年6月公告
        if announce_date and not pd.isna(announce_date):
            ad = pd.Timestamp(announce_date)
            year = ad.year - 1 if ad.month <= 8 else ad.year
        else:
            year = None
        return '年报', year

    elif div_type == '中期分红':
        if announce_date and not pd.isna(announce_date):
            ad = pd.Timestamp(announce_date)
            return '中报', ad.year
        return '中报', None

    elif div_type == '季度分红':
        # 季度分红根据公告日期推断：Q1(3-5月), Q2/中报(6-8月), Q3(9-11月), Q4/年报(12-2月)
        if announce_date and not pd.isna(announce_date):
            ad = pd.Timestamp(announce_date)
            month = ad.month
            if month >= 9 and month <= 11:
                return '三季报', ad.year
            elif month >= 3 and month <= 5:
                return '一季报', ad.year
            elif month >= 6 and month <= 8:
                return '中报', ad.year
            elif month == 12 or month <= 2:
                # 12月可能是三季报，1-2月可能是上年年报
                if month == 12:
                    return '三季报', ad.year
                else:
                    return '年报', ad.year - 1
        return None, None

    elif div_type == '特别分红':
        # 特别分红按公告日期推断
        if announce_date and not pd.isna(announce_date):
            ad = pd.Timestamp(announce_date)
            month = ad.month
            if month == 12:
                # 12月的特别分红通常对应三季报
                return '三季报', ad.year
            elif month >= 6 and month <= 8:
                # 6-8月的特别分红通常对应年报（特别分红在年报之外额外发放）
                # 但这种情况很少见，先归为年报
                return '年报', ad.year - 1 if month <= 8 else ad.year
            else:
                # 其他月份的特别分红，保守归为公告日前最近的报告期
                if month >= 9:
                    return '三季报', ad.year
                elif month >= 3:
                    return '中报', ad.year
                else:
                    return '年报', ad.year - 1
        return None, None

    # 股改分红等忽略
    return None, None


def get_dividend_years_data(code: str):
    """
    从 akshare stock_dividend_cninfo 获取单只股票的分红数据，
    转换为 years_data 格式（与日报系统一致）。

    Returns:
        dict: {自然年: [{period, amount, announce_date}, ...]}
        每条记录的 amount 是每股分红（已除以10）。
        失败返回 None。
    """
    try:
        import akshare as ak
        df = ak.stock_dividend_cninfo(symbol=code)
        if df is None or df.empty:
            return None

        years_data = {}

        for _, row in df.iterrows():
            # 只取有派息的记录
            payout = row.get('派息比例', 0)
            try:
                payout = float(payout)
            except (ValueError, TypeError):
                continue
            if pd.isna(payout) or payout <= 0:
                continue

            # 只取除权日已确定的记录
            ex_date = row.get('除权日')
            if pd.isna(ex_date) or ex_date is pd.NaT:
                continue

            div_type = row.get('分红类型', '')
            report_time = row.get('报告时间')
            announce_date = row.get('实施方案公告日期')

            # 跳过股改分红等
            if div_type == '股改分红':
                continue

            # 推断报告期和年份
            period, year = _classify_period(div_type, report_time, announce_date)
            if period is None or year is None:
                continue

            if period not in PERIOD_SLOTS:
                continue

            # amount 是每股分红（cninfo 返回的是每10股，除以10）
            amount = payout / 10.0

            # 解析公告日期
            ad = None
            if announce_date and not pd.isna(announce_date):
                ad = pd.Timestamp(announce_date)

            if year not in years_data:
                years_data[year] = []
            years_data[year].append({
                'period': period,
                'amount': amount,
                'announce_date': ad,
            })

        return years_data if years_data else None

    except Exception:
        return None


def filter_years_data_by_date(years_data, cutoff_date):
    """
    按公告日期截取分红数据：只保留 announce_date <= cutoff_date 的记录。

    用于回测中模拟"该日期时已知的信息"。

    Args:
        years_data: {自然年: [{period, amount, announce_date}, ...]}
        cutoff_date: pd.Timestamp 或 date

    Returns:
        过滤后的 years_data（新 dict，不修改原始数据）
    """
    if not years_data:
        return {}
    if isinstance(cutoff_date, (pd.Timestamp, pd.Timestamp)):
        cutoff = cutoff_date
    else:
        cutoff = pd.Timestamp(cutoff_date)

    filtered = {}
    for yr, records in years_data.items():
        valid = [r for r in records if r.get('announce_date') is not None and r['announce_date'] <= cutoff]
        if valid:
            filtered[yr] = valid
    return filtered


def calc_ttm_dividend_yield(years_data, price, cutoff_date=None):
    """
    计算指定日期的TTM股息率。

    Args:
        years_data: {自然年: [{period, amount, announce_date}, ...]}
        price: 当前股价
        cutoff_date: 截止日期（用于回测），None 表示用全部数据

    Returns:
        股息率（小数），如 0.05 表示5%，无法计算返回 None
    """
    if price <= 0:
        return None

    if cutoff_date is not None:
        data = filter_years_data_by_date(years_data, cutoff_date)
    else:
        data = years_data

    if not data:
        return None

    ttm = calc_ttm_dividend(data)
    if ttm <= 0:
        return None

    return ttm / price
