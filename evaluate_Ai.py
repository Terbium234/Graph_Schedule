import os
from openai import OpenAI
from anthropic import Anthropic
from google import genai
import time

import json
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib

import japanize_matplotlib  # これをインポートするだけ！

from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
from collections import defaultdict



# Mac
matplotlib.rcParams["font.family"] = "Hiragino Sans"
GEMINI_MODEL = "gemini-2.5-flash"



def load_test_cases():

    test_cases = []

    testcase_dir = Path("test_cases")

    for file in testcase_dir.glob("*.json"):

        with open(
            file,
            "r",
            encoding="utf-8"
        ) as f:

            test_case = json.load(f)

        test_cases.append(test_case)

    return test_cases

def det_overlap(fixed_events,
    scheduled_tasks):

    items = []

    # ----------------------------
    # fixed events
    # ----------------------------

    for e in fixed_events:

        items.append(
            {
                "type": "fixed",
                "title": e["title"],
                "start": datetime.fromisoformat(
                    e["start"]
                ),
                "end": datetime.fromisoformat(
                    e["end"]
                ),
            }
        )

    # ----------------------------
    # tasks
    # ----------------------------

    for t in scheduled_tasks:

        items.append(
            {
                "type": "task",
                "title": t["task"],
                "start": datetime.fromisoformat(
                    t["start"]
                ),
                "end": datetime.fromisoformat(
                    t["end"]
                ),
            }
        )

    # ----------------------------
    # overlap check
    # ----------------------------
#

    items.sort(
        key=lambda x: x["start"]
    )

    for i in range(len(items) - 1):

        current = items[i]
        nxt = items[i + 1]

        if current["end"] > nxt["start"]:

            raise ValueError(
                "\n"
                f"Overlap detected\n"
                f"{current['title']}\n"
                f"{nxt['title']}"
            )





def plot_schedule(
    fixed_events,
    scheduled_tasks,
    case_name
):
    from collections import defaultdict

    items = []

    # ----------------------------
    # fixed events
    # ----------------------------
    for e in fixed_events:
        items.append(
            {
                "type": "fixed",
                "title": e["title"],
                "start": datetime.fromisoformat(e["start"]),
                "end": datetime.fromisoformat(e["end"]),
            }
        )

    # ----------------------------
    # tasks
    # ----------------------------
    for t in scheduled_tasks:
        items.append(
            {
                "type": "task",
                "title": t["task"],
                "start": datetime.fromisoformat(t["start"]),
                "end": datetime.fromisoformat(t["end"]),
            }
        )

    # ----------------------------
    # 日付ごとにアイテムを分類
    # ----------------------------
    items_by_date = defaultdict(list)
    for item in items:
        date_str = item["start"].date().isoformat()
        items_by_date[date_str].append(item)

    dates = sorted(items_by_date.keys())
    if not dates:
        print("表示するスケジュールがありません。")
        return

    # ----------------------------
    # レーン計算（高さの事前見積もり）
    # ----------------------------
    date_data = {}
    total_lanes = 0

    for date_str in dates:
        daily_items = items_by_date[date_str]
        daily_items.sort(key=lambda x: x["start"])

        lanes = []
        for item in daily_items:
            placed = False
            for lane_id, lane_end in enumerate(lanes):
                if item["start"] >= lane_end:
                    item["lane"] = lane_id
                    lanes[lane_id] = item["end"]
                    placed = True
                    break

            if not placed:
                item["lane"] = len(lanes)
                lanes.append(item["end"])

        date_data[date_str] = {
            "items": daily_items,
            "lanes": lanes
        }
        total_lanes += max(1, len(lanes))

    # ----------------------------
    # plot (全日付を縦に並べて一気に描画)
    # ----------------------------
    num_dates = len(dates)
    
    # 全体の高さを計算（レーン数と日付間の余白を考慮）
    fig_height = max(4, total_lanes * 1.0 + num_dates * 2.0)
    
    fig, axes = plt.subplots(
        nrows=num_dates,
        ncols=1,
        figsize=(15, fig_height),
        squeeze=False  # 日数が1日の場合でもaxesを2次元配列として扱うための設定
    )

    for i, date_str in enumerate(dates):
        ax = axes[i, 0]
        data = date_data[date_str]
        daily_items = data["items"]
        lanes = data["lanes"]

        for item in daily_items:
            duration = item["end"] - item["start"]
            color = "tab:red" if item["type"] == "fixed" else "tab:blue"
            y = item["lane"]

            ax.barh(
                y=y,
                width=duration,
                left=item["start"],
                height=0.6,
                color=color,
                alpha=0.8,
            )

            center = item["start"] + duration / 2
            ax.text(
                center,
                y,
                item["title"],
                ha="center",
                va="center",
                fontsize=9,
                color="white",
            )

        ax.set_yticks(range(len(lanes)))
        ax.set_yticklabels([f"Lane {j}" for j in range(len(lanes))])

        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.xaxis.set_major_locator(mdates.HourLocator())
        ax.grid(axis="x", linestyle="--", alpha=0.3)

        ax.set_xlabel("Time")
        ax.set_ylabel("")

        title_text = f"{date_str}"
        if case_name:
            title_text = f"{case_name} - {date_str}"
        ax.set_title(title_text)

    plt.tight_layout()
    plt.show()

def parse_schedule(text):
    # 💡 もしすでに辞書やリスト（dict/list）になっている場合は、パースせずにそのまま返す
    if isinstance(text, (dict, list)):
        return text

    # 文字列（str）の場合のみ、これまでの strip などの処理を行う
    text = text.strip()

    if text.startswith("```"):
        lines = text.splitlines()
        lines = [line for line in lines if not line.startswith("```")]
        text = "\n".join(lines)

    return json.loads(text)


def build_prompt(test_case):

    return f"""
あなたは優秀なスケジューリングAIです。

固定予定:
{test_case["fixed_events"]}

タスク:
{test_case["tasks"]}

制約（厳守）:
- titleはタスクのタイトルである、
- durationはタスクにかかる時間を示す
- deadlineはタスクの締切であり、厳守する
- priorityは優先度であり、数値が高いほど優先する
- 固定予定は変更不可
- タスクは必要なら分割可能
- 各event同士、task同士、eventとtaskの間は最低15分開ける
- 1スパンの最低時間30分
- 1スパンの最大時間120分
- 稼働可能時間は9:00~12:30, 13:30~19:00, 20:00~23:00
- taskとeventが同じ時間に重なることは厳禁
- 1日あたりのタスクとスケジュールの合計時間にできるだけ偏りがないようにする(少しの偏りは許容)




出力の前に：
- スケジュールを生成したら、以上の事柄を確認してから出力に移ること


出力形式:

[
  {{
    "task": "...",
    "start": "...",
    "end": "..."
  }}
]

JSONのみを出力してください。
"""


# ==========================================
# OpenAI
# ==========================================

def run_openai(prompt):

    client = OpenAI(
        api_key=os.environ["OPENAI_API_KEY"]
    )

    response = client.responses.create(
        model="gpt-5",
        input=prompt,
    )

    return response.output_text


# ==========================================
# Claude
# ==========================================

def run_claude(prompt):

    client = Anthropic(
        api_key=os.environ["ANTHROPIC_API_KEY"]
    )

    response = client.messages.create(
        model="claude-sonnet-4",
        max_tokens=4000,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.content[0].text


def run_gemini(prompt):

    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"]
    )

    for attempt in range(5):

        try:

            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
            )

            return response.text

        except Exception as e:

            print(f"retry {attempt+1}: {e}")

            time.sleep(10)

    raise RuntimeError("Gemini failed")

# ==========================================
# 評価実行
# ==========================================

def evaluate_models(test_case,prompt_):

    # prompt = build_prompt(test_case)
    prompt = prompt_

    results = {}

    providers = [
        # ("OpenAI", run_openai),
        # ("Claude", run_claude),
        ("Gemini", run_gemini),
    ]

    for name, func in providers:

        try:
            print(f"{name} 実行中...")

            results[name] = func(prompt)

        except Exception as e:

            results[name] = (
                f"ERROR: {type(e).__name__}: {e}"
            )

    return results


# ==========================================
# メイン
# ==========================================

def main():


    # print()
    # print("=" * 80)
    # print("比較結果")
    # print("=" * 80)
    ai_name = 'Gemini'
    vendor = 'Gemini'


    # ai_name = 'openAI'
    # vendor = 'openAI'

    Test_cases = load_test_cases()
    # print(Test_cases)

    for test_case in Test_cases:

        error_Max = 5
        results = None

        for num_error in range(error_Max):

            if(num_error <= 1):
                prompt = build_prompt(test_case)
                results = evaluate_models(test_case,prompt)
                print(results)
            else:
                prompt = build_prompt(test_case)
                results = evaluate_models(test_case,prompt)


            # # エラー応答はスキップ
            # if ai_name is None:
            #     continue

            # if isinstance(ai_name, str) and ai_name.startswith("ERROR:"):
            #     continue

            try:

                parsed_output = parse_schedule(
                    results[ai_name]
                )
                print(parsed_output)

                
                plot_schedule(
                        test_case["fixed_events"],
                        parsed_output,
                        f"{test_case['name']} ({vendor})"
                )
                    
                

                break;

            except Exception as e:

                print(
                    f"Parse Error ({vendor}): {e}"
                )




if __name__ == "__main__":
    main()