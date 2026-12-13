import json
from datetime import datetime
from io import BytesIO

import altair as alt
import gspread
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from google.oauth2.service_account import Credentials
from PIL import Image

# --- ページ設定 ---
st.set_page_config(page_title="AIレシート家計簿", page_icon="🧾", layout="wide")

CATEGORIES = [
    "食費",
    "外食",
    "日用品",
    "交通・車",
    "医療・健康",
    "衣料・美容",
    "教養・娯楽",
    "住居・光熱",
    "その他",
]

CATEGORY_COLOR_DOMAIN = CATEGORIES
CATEGORY_COLOR_RANGE = [
    "#4E79A7",  # 食費
    "#F28E2B",  # 外食
    "#59A14F",  # 日用品
    "#E15759",  # 交通・車
    "#76B7B2",  # 医療・健康
    "#EDC948",  # 衣料・美容
    "#B07AA1",  # 教養・娯楽
    "#FF9DA7",  # 住居・光熱
    "#9C755F",  # その他
]

HEADERS = ["日付", "時刻", "店舗名", "商品名", "金額", "カテゴリ", "登録日時"]


# --- 認証・クライアント取得 ---
def get_gemini_client() -> genai.Client:
    api_key = st.secrets.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        st.error("`.streamlit/secrets.toml` に `GEMINI_API_KEY` を設定してください。")
        st.stop()
    return genai.Client(api_key=api_key)


@st.cache_resource
def get_worksheet():
    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    if "gcp_service_account" in st.secrets:
        creds = Credentials.from_service_account_info(
            dict(st.secrets["gcp_service_account"]), scopes=scopes
        )
    else:
        creds = Credentials.from_service_account_file("service_account.json", scopes=scopes)

    gc = gspread.authorize(creds)
    spreadsheet_id = st.secrets.get("SPREADSHEET_ID", "").strip()
    if not spreadsheet_id:
        st.error("`.streamlit/secrets.toml` に `SPREADSHEET_ID` を設定してください。")
        st.stop()

    sh = gc.open_by_key(spreadsheet_id)
    ws = sh.sheet1

    first_row = ws.row_values(1)
    if not first_row:
        ws.append_row(HEADERS)
    return ws


# --- レシート解析（Gemini AI-OCR） ---
def analyze_receipt(image: Image.Image) -> dict:
    client = get_gemini_client()

    img_copy = image.copy()
    img_copy.thumbnail((1600, 1600))
    buf = BytesIO()
    img_copy.save(buf, format="JPEG", quality=85)
    jpeg_bytes = buf.getvalue()

    prompt = f"""
あなたは家計簿用のレシート読み取りアシスタントです。
レシート画像を読み取り、JSONのみを出力してください。

出力仕様：
- date: 購入日（"YYYY-MM-DD" 形式。不明な場合は "{datetime.now().strftime('%Y-%m-%d')}"）
- time: 購入時刻（"HH:MM" 形式。不明な場合は ""）
- store: 店舗名（不明な場合は "不明店舗"）
- items: 商品明細の配列。各要素は以下を持つ：
  - name: 商品名（文字列）
  - price: 金額（整数。値引き行などは負の整数にするか、対象商品に反映）
  - category: 次のリストから最も適切なものを1つ選択：{CATEGORIES}
- total: レシート合計金額（整数。不明な場合は 0）
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[
            types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
            prompt,
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
        ),
    )

    return json.loads(response.text)


# --- スプレッドシート読み込み・書き込み ---
def load_records_df(ws) -> pd.DataFrame:
    rows = ws.get_all_values()
    if not rows:
        return pd.DataFrame(columns=HEADERS)

    if rows[0][: len(HEADERS)] != HEADERS:
        data = rows
    else:
        data = rows[1:]

    if not data:
        return pd.DataFrame(columns=HEADERS)

    normalized = [r[: len(HEADERS)] + [""] * max(0, len(HEADERS) - len(r)) for r in data]
    df = pd.DataFrame(normalized, columns=HEADERS)
    df["金額"] = pd.to_numeric(df["金額"], errors="coerce").fillna(0).astype(int)
    df["カテゴリ"] = df["カテゴリ"].apply(lambda c: c if c in CATEGORIES else "その他")
    return df


def append_rows_to_sheet(ws, rows_to_add: list[list]):
    ws.append_rows(rows_to_add, value_input_option="USER_ENTERED")


def overwrite_sheet_with_df(ws, df: pd.DataFrame):
    out_df = df[HEADERS].copy()
    out_df["金額"] = pd.to_numeric(out_df["金額"], errors="coerce").fillna(0).astype(int)
    values = [HEADERS] + out_df.astype(str).values.tolist()
    ws.clear()
    ws.update(values=values, value_input_option="USER_ENTERED")


def render_category_colored_chart(target_df: pd.DataFrame):
    cat_df = (
        target_df.groupby("カテゴリ", as_index=False)["金額"]
        .sum()
        .sort_values("金額", ascending=False)
    )
    if cat_df.empty or cat_df["金額"].sum() == 0:
        st.info("表示できるカテゴリ別データがありません。")
        return

    chart = (
        alt.Chart(cat_df)
        .mark_bar()
        .encode(
            x=alt.X("金額:Q", title="支出額（円）"),
            y=alt.Y("カテゴリ:N", sort="-x", title="カテゴリ"),
            color=alt.Color(
                "カテゴリ:N",
                scale=alt.Scale(domain=CATEGORY_COLOR_DOMAIN, range=CATEGORY_COLOR_RANGE),
                legend=alt.Legend(title="カテゴリ"),
            ),
            tooltip=[
                alt.Tooltip("カテゴリ:N", title="カテゴリ"),
                alt.Tooltip("金額:Q", title="金額（円）", format=","),
            ],
        )
        .properties(height=300)
    )
    st.altair_chart(chart, use_container_width=True)


def render_month_view(full_df: pd.DataFrame, month_df: pd.DataFrame, tab_key: str, is_all: bool):
    total_spend = int(month_df["金額"].sum())
    item_count = len(month_df)

    m1, m2 = st.columns(2)
    with m1:
        st.metric("合計支出", f"{total_spend:,} 円")
    with m2:
        st.metric("明細件数", f"{item_count:,} 件")

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        st.markdown("#### カテゴリ別支出（色分け）")
        render_category_colored_chart(month_df)

    with col_right:
        if is_all:
            st.markdown("#### 月別支出推移")
            monthly_series = full_df.groupby("年月")["金額"].sum().sort_index()
            st.bar_chart(monthly_series, height=300)
        else:
            st.markdown("#### カテゴリ別内訳")
            summary_tbl = (
                month_df.groupby("カテゴリ", as_index=False)["金額"]
                .sum()
                .sort_values("金額", ascending=False)
            )
            st.dataframe(summary_tbl, use_container_width=True, hide_index=True, height=300)

    st.markdown("#### 明細一覧（編集・削除可能）")
    st.caption("表のセルを直接クリックして修正したり、行を選択して削除したりできます。")

    editable_source = month_df[HEADERS].copy().reset_index().rename(columns={"index": "_orig_idx"})

    edited_view = st.data_editor(
        editable_source,
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key=f"editor_{tab_key}",
        column_config={
            "_orig_idx": None,
            "日付": st.column_config.TextColumn("日付"),
            "時刻": st.column_config.TextColumn("時刻"),
            "店舗名": st.column_config.TextColumn("店舗名"),
            "商品名": st.column_config.TextColumn("商品名"),
            "金額": st.column_config.NumberColumn("金額（円）", step=1),
            "カテゴリ": st.column_config.SelectboxColumn("カテゴリ", options=CATEGORIES),
            "登録日時": st.column_config.TextColumn("登録日時"),
        },
    )

    if st.button("💾 明細の変更をスプレッドシートに保存", key=f"save_{tab_key}"):
        try:
            updated_full = full_df[HEADERS].copy()
            if is_all:
                merged_df = edited_view[HEADERS].copy()
            else:
                target_indices = month_df.index.tolist()
                remaining_df = updated_full.drop(index=target_indices)
                new_rows_df = edited_view[HEADERS].copy()
                merged_df = pd.concat([remaining_df, new_rows_df], ignore_index=True)

            overwrite_sheet_with_df(ws, merged_df)
            st.success("明細の変更をスプレッドシートに反映しました！")
            st.rerun()
        except Exception as e:
            st.error(f"更新エラー: {e}")


def init_manual_entry():
    now = datetime.now()
    st.session_state["parsed_receipt"] = {
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M"),
        "store": "",
        "total": None,
    }
    st.session_state["edit_df"] = pd.DataFrame(
        [{"商品名": "", "金額": 0, "カテゴリ": "食費"}],
        columns=["商品名", "金額", "カテゴリ"],
    )
    st.session_state["entry_mode"] = "manual"


# --- UI本体 ---
st.title("🧾 AIレシート家計簿")

ws = get_worksheet()
tab_input, tab_summary = st.tabs(["📷 支出登録", "📊 月別集計・明細"])

# === タブ1：支出登録（AI読み取り ＋ 手動入力） ===
with tab_input:
    input_mode = st.radio(
        "登録方法を選択",
        options=["📷 レシート画像からAI読み取り", "✍️ レシートなし（手動入力）"],
        horizontal=True,
        key="main_input_mode",
    )

    if input_mode == "✍️ レシートなし（手動入力）":
        if st.session_state.get("entry_mode") != "manual" or "edit_df" not in st.session_state:
            init_manual_entry()

    if input_mode == "📷 レシート画像からAI読み取り":
        if st.session_state.get("entry_mode") == "manual":
            st.session_state.pop("parsed_receipt", None)
            st.session_state.pop("edit_df", None)
            st.session_state["entry_mode"] = "ocr"

        col_img, col_edit = st.columns([1, 1.4])

        with col_img:
            st.subheader("1. 取得方法を選んで画像を用意")
            capture_type = st.radio(
                "画像の取得方法",
                options=["📁 画像アップロード", "📸 カメラ撮影"],
                horizontal=True,
                key="ocr_capture_type",
            )

            if st.session_state.get("last_capture_type") != capture_type:
                st.session_state["last_capture_type"] = capture_type
                st.session_state.pop("parsed_receipt", None)
                st.session_state.pop("edit_df", None)

            source_file = None
            if capture_type == "📁 画像アップロード":
                source_file = st.file_uploader(
                    "レシート画像ファイルを選択",
                    type=["jpg", "jpeg", "png", "webp"],
                    key="receipt_uploader",
                )
            else:
                st.caption("カメラのアクセス許可を求められた場合は「許可」を押してください。")
                source_file = st.camera_input(
                    "レシートを撮影",
                    key="receipt_camera",
                )

            if source_file is not None:
                pil_image = Image.open(source_file)
                if capture_type == "📁 画像アップロード":
                    st.image(pil_image, caption="選択中のレシート", use_container_width=True)

                if st.button("🤖 AIで読み取る", type="primary", use_container_width=True):
                    with st.spinner("Geminiでレシートを解析中..."):
                        try:
                            parsed = analyze_receipt(pil_image)
                            st.session_state["parsed_receipt"] = parsed
                            st.session_state["entry_mode"] = "ocr"

                            items = parsed.get("items", [])
                            edit_rows = []
                            for it in items:
                                cat = it.get("category", "その他")
                                if cat not in CATEGORIES:
                                    cat = "その他"
                                edit_rows.append(
                                    {
                                        "商品名": str(it.get("name", "")),
                                        "金額": int(it.get("price", 0) or 0),
                                        "カテゴリ": cat,
                                    }
                                )
                            st.session_state["edit_df"] = pd.DataFrame(
                                edit_rows, columns=["商品名", "金額", "カテゴリ"]
                            )
                        except Exception as e:
                            st.error(f"解析エラー: {e}")

        target_container = col_edit
    else:
        target_container = st.container()

    with target_container:
        if input_mode == "📷 レシート画像からAI読み取り":
            st.subheader("2. 読み取り結果の確認・修正")
        else:
            head_c1, head_c2 = st.columns([4, 1])
            with head_c1:
                st.subheader("手動で支出を入力")
            with head_c2:
                if st.button("🧹 入力をリセット", use_container_width=True):
                    init_manual_entry()
                    st.rerun()

        if "parsed_receipt" in st.session_state and "edit_df" in st.session_state:
            parsed = st.session_state["parsed_receipt"]
            c1, c2, c3 = st.columns(3)
            with c1:
                rec_date = st.text_input("日付 (YYYY-MM-DD)", value=str(parsed.get("date") or ""))
            with c2:
                rec_time = st.text_input("時刻 (HH:MM)", value=str(parsed.get("time") or ""))
            with c3:
                rec_store = st.text_input(
                    "店舗名・支払先",
                    value=str(parsed.get("store") or ""),
                    placeholder="例：自販機、駐車場、Amazon など",
                )

            st.caption("表の下部「+」ボタンで行を追加できます。")
            edited_df = st.data_editor(
                st.session_state["edit_df"],
                num_rows="dynamic",
                use_container_width=True,
                key="input_items_editor",
                column_config={
                    "商品名": st.column_config.TextColumn("商品名・内容", required=True),
                    "金額": st.column_config.NumberColumn("金額（円）", step=1),
                    "カテゴリ": st.column_config.SelectboxColumn(
                        "カテゴリ", options=CATEGORIES, required=True
                    ),
                },
            )

            items_sum = int(pd.to_numeric(edited_df["金額"], errors="coerce").fillna(0).sum())
            receipt_total = parsed.get("total")
            st.info(
                f"明細合計：**{items_sum:,} 円**"
                + (f"（レシート記載合計：{int(receipt_total):,} 円）" if receipt_total else "")
            )

            if st.button("✅ スプレッドシートに保存", type="primary", use_container_width=True):
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                rows_to_save = []
                for _, row in edited_df.iterrows():
                    name = str(row.get("商品名", "")).strip()
                    price = int(pd.to_numeric(row.get("金額", 0), errors="coerce") or 0)
                    cat = str(row.get("カテゴリ", "その他"))
                    if name or price != 0:
                        rows_to_save.append(
                            [rec_date, rec_time, rec_store, name, price, cat, now_str]
                        )

                if not rows_to_save:
                    st.warning("保存する明細がありません。商品名または金額を入力してください。")
                else:
                    try:
                        append_rows_to_sheet(ws, rows_to_save)
                        st.success(f"{len(rows_to_save)} 件の明細をスプレッドシートに保存しました！")
                        if st.session_state.get("entry_mode") == "manual":
                            init_manual_entry()
                        else:
                            del st.session_state["parsed_receipt"]
                            del st.session_state["edit_df"]
                        st.rerun()
                    except Exception as e:
                        st.error(f"保存エラー: {e}")
        else:
            st.caption("左側から画像を用意し、「AIで読み取る」を押すとここに明細が表示されます。")

# === タブ2：月別集計・明細（月ごとのタブ分け） ===
with tab_summary:
    top_col1, top_col2 = st.columns([6, 1])
    with top_col2:
        if st.button("🔄 更新", use_container_width=True):
            st.cache_resource.clear()
            st.rerun()

    try:
        df = load_records_df(ws)
    except Exception as e:
        st.error(f"データ読み込みエラー: {e}")
        st.stop()

    if df.empty:
        st.info("まだ家計簿データがありません。「支出登録」タブから最初の1件を追加してみてください。")
    else:
        df["年月"] = df["日付"].astype(str).str.slice(0, 7)
        valid_months = sorted(
            [m for m in df["年月"].dropna().unique() if len(m) == 7 and m[:4].isdigit()],
            reverse=True,
        )
        has_other_month = (df["年月"] == "") | (~df["年月"].isin(valid_months))
        month_tabs_labels = ["すべて"] + valid_months + (["その他日付"] if has_other_month.any() else [])

        month_tabs = st.tabs(month_tabs_labels)

        for idx, label in enumerate(month_tabs_labels):
            with month_tabs[idx]:
                if label == "すべて":
                    sub_df = df
                    render_month_view(df, sub_df, tab_key="all", is_all=True)
                elif label == "その他日付":
                    sub_df = df[has_other_month]
                    render_month_view(df, sub_df, tab_key="other_date", is_all=False)
                else:
                    sub_df = df[df["年月"] == label]
                    render_month_view(df, sub_df, tab_key=f"m_{label}", is_all=False)