import re
import numpy as np
import pandas as pd

def extract_subdistrict(address):
    """ดึงข้อมูลแขวงจากที่อยู่"""
    if not isinstance(address, str):
        return None
    match = re.search(r'แขวง\s*([^\s]+)', address)
    if match:
        return match.group(1)
    return None

def extract_district(address):
    """ดึงข้อมูลเขตจากที่อยู่"""
    if not isinstance(address, str):
        return None
    match = re.search(r'เขต\s*([^\s]+)', address)
    if match:
        return match.group(1)
    return None

def recover_type_smart(row):
    """กู้คืนประเภทปัญหาจาก Comment หากข้อมูลสูญหาย"""
    keyword_map = {
        'ถนน': ['หลุม', 'บ่อ', 'ยางมะตอย', 'ทรุด', 'พัง', 'ผิวจราจร', 'road', 'surface'],
        'ทางเท้า': ['ฟุตบาท', 'ทางเดิน', 'กระเบื้อง', 'sidewalk', 'footpath', 'อิฐ'],
        'แสงสว่าง': ['ไฟ', 'มืด', 'ดับ', 'ส่องสว่าง', 'light', 'lamp'],
        'ความสะอาด': ['ขยะ', 'สกปรก', 'เหม็น', 'รก', 'dirty', 'trash', 'rubbish'],
        'กีดขวาง': ['จอด', 'ขวาง', 'ร้านค้า', 'แผงลอย', 'block'],
        'ท่อระบายน้ำ': ['ท่อ', 'ฝา', 'ระบาย', 'drain'],
        'น้ำท่วม': ['ท่วม', 'ขัง', 'flood', 'water'],
        'จราจร': ['รถติด', 'รถมาก', 'traffic', 'jam'],
        'สายไฟ': ['สาย', 'ห้อย', 'ระโยง', 'cable', 'wire'],
        'ต้นไม้': ['ต้นไม้', 'กิ่ง', 'ตัด', 'หญ้า', 'tree', 'branch'],
        'สัตว์จรจัด': ['หมา', 'แมว', 'สุนัข', 'กัด', 'เห่า', 'dog', 'cat'],
        'เสียงรบกวน': ['เสียง', 'ดัง', 'เพลง', 'noise', 'loud'],
        'คลอง': ['คลอง', 'น้ำเสีย', 'canal'],
        'PM2.5': ['ฝุ่น', 'ควัน', 'dust', 'pm', 'อากาศ'],
        'ความปลอดภัย': ['อันตราย', 'โจร', 'ขโมย', 'เปลี่ยว', 'safe', 'crime'],
        'ป้าย': ['ป้าย', 'sign'],
        'สะพาน': ['สะพาน', 'bridge', 'overpass']
    }

    current_type = row['type']
    comment = str(row['comment'])

    is_empty = False
    if isinstance(current_type, list):
        if len(current_type) == 0: is_empty = True
        elif len(current_type) == 1 and current_type[0] == '': is_empty = True
    elif pd.isna(current_type):
        is_empty = True

    if not is_empty:
        return current_type

    found_tags = set()
    for tag, keywords in keyword_map.items():
        for word in keywords:
            if word in comment:
                found_tags.add(tag)
                break

    if len(found_tags) > 0:
        return list(found_tags)
    else:
        return ['Unspecified']

def clean_and_process_data(df):
    """ฟังก์ชันหลักสำหรับทำความสะอาดข้อมูล"""
    print("Cleaning data...")
    df = df.copy()
    df.drop_duplicates(inplace=True)

    # Process 'type' column
    df['type'] = df['type'].str.strip("{}").str.split(",")

    # Filter Bangkok and drop unused columns
    df = df[df['province'].str.contains('กรุงเทพ', na=False)]
    cols_to_drop = ['photo','photo_after','coords','province','star','state','count_reopen','last_activity']
    df.drop(columns=[c for c in cols_to_drop if c in df.columns], inplace=True)

    # Extract locations
    extracted_sub = df['address'].apply(extract_subdistrict)
    extracted_dist = df['address'].apply(extract_district)
    df['subdistrict'] = df['subdistrict'].fillna(extracted_sub)
    df['district'] = df['district'].fillna(extracted_dist)

    # Clean location text
    df['district'] = df['district'].apply(lambda x: np.nan if x in [None, [], ''] else x)
    df['subdistrict'] = df['subdistrict'].apply(lambda x: np.nan if x in [None, [], ''] else x)
    df.dropna(subset=['district','subdistrict'], inplace=True)

    # Filter valid districts
    valid_districts = [
        "พระนคร", "ดุสิต", "หนองจอก", "บางรัก", "บางเขน", "บางกะปิ", "ปทุมวัน",
        "ป้อมปราบศัตรูพ่าย", "พระโขนง", "มีนบุรี", "ลาดกระบัง", "ยานนาวา",
        "สัมพันธวงศ์", "พญาไท", "ธนบุรี", "บางกอกใหญ่", "ห้วยขวาง", "คลองสาน",
        "ตลิ่งชัน", "บางกอกน้อย", "บางขุนเทียน", "ภาษีเจริญ", "หนองแขม",
        "ราษฎร์บูรณะ", "บางพลัด", "ดินแดง", "บึงกุ่ม", "สาทร", "บางซื่อ",
        "จตุจักร", "บางคอแหลม", "ประเวศ", "คลองเตย", "สวนหลวง", "จอมทอง",
        "ดอนเมือง", "ราชเทวี", "ลาดพร้าว", "วัฒนา", "บางแค", "หลักสี่",
        "สายไหม", "คันนายาว", "สะพานสูง", "วังทองหลาง", "คลองสามวา", "บางนา",
        "ทวีวัฒนา", "ทุ่งครุ", "บางบอน"
    ]
    df['district'] = df['district'].str.strip()
    df = df[df['district'].isin(valid_districts)]

    # Date conversion
    df['timestamp'] = pd.to_datetime(df['timestamp'], format='mixed')
    df['timestamp_thai'] = df['timestamp'].dt.tz_convert('Asia/Bangkok')
    df['year'] = df['timestamp_thai'].dt.year
    df['month'] = df['timestamp_thai'].dt.month
    df['day'] = df['timestamp_thai'].dt.day
    df.drop(columns=['timestamp','timestamp_thai'], inplace=True)

    # Recover types
    df['type'] = df.apply(recover_type_smart, axis=1)
    df = df[~df['type'].apply(lambda x: set(x) == {'Unspecified'} if isinstance(x, list) else False)]

    # Explode types (แปลง list เป็นหลายบรรทัด)
    df = df.explode('type')

    return df

def feature_engineering(df):
    """สร้าง Features สำหรับ ML Model"""
    print("Engineering features...")
    df['date_obj'] = pd.to_datetime(df[['year', 'month', 'day']])

    # Aggregate data to daily counts per subdistrict per type
    daily_data = pd.crosstab(
        index=[df['date_obj'], df['subdistrict']],
        columns=df['type']
    ).reset_index()

    # Time features
    daily_data['year'] = daily_data['date_obj'].dt.year
    daily_data['month'] = daily_data['date_obj'].dt.month
    daily_data['day'] = daily_data['date_obj'].dt.day
    daily_data['day_of_week'] = daily_data['date_obj'].dt.dayofweek
    daily_data['day_of_year'] = daily_data['date_obj'].dt.dayofyear

    # Cyclical features
    daily_data['month_sin'] = np.sin(2 * np.pi * daily_data['month'] / 12)
    daily_data['month_cos'] = np.cos(2 * np.pi * daily_data['month'] / 12)
    daily_data['dow_sin'] = np.sin(2 * np.pi * daily_data['day_of_week'] / 7)
    daily_data['dow_cos'] = np.cos(2 * np.pi * daily_data['day_of_week'] / 7)

    daily_data.to_csv('data/processed/prep1.csv')
    return daily_data

def split_data(daily_data):
    """แบ่งข้อมูล Train/Val/Test ตามช่วงเวลา"""
    daily_data['date_obj'] = pd.to_datetime(daily_data['date_obj'], errors='coerce')

    train_start_date = daily_data['date_obj'].min()
    train_end_date = pd.Timestamp('2024-06-30')
    val_start_date = pd.Timestamp('2024-07-01')
    val_end_date = pd.Timestamp('2024-09-30')
    test_start_date = pd.Timestamp('2024-10-01')
    test_end_date = pd.Timestamp('2025-01-31')

    train_df = daily_data[
        (daily_data['date_obj'] >= train_start_date) &
        (daily_data['date_obj'] <= train_end_date)
    ].copy()

    val_df = daily_data[
        (daily_data['date_obj'] >= val_start_date) &
        (daily_data['date_obj'] <= val_end_date)
    ].copy()

    test_df = daily_data[
        (daily_data['date_obj'] >= test_start_date) &
        (daily_data['date_obj'] <= test_end_date)
    ].copy()

    target_cols = [c for c in daily_data.columns if c not in [
        'date_obj', 'subdistrict', 'year', 'month', 'day',
        'day_of_week', 'day_of_year', 'month_sin', 'month_cos',
        'dow_sin', 'dow_cos'
    ]]

    feature_cols = [
        'subdistrict', 'year', 'month', 'day', 'day_of_week',
        'day_of_year', 'month_sin', 'month_cos', 'dow_sin', 'dow_cos'
    ]

    return train_df, val_df, test_df, feature_cols, target_cols
