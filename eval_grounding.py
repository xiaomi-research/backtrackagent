# 范围计算2
import re
import pandas as pd


def agent_acc(name):
    df = pd.read_csv(name)

    pattern_plan = r"Plan:\n(.*?)\n"
    pattern_position = r"position=(\[.*?\])"

    answer_action = []
    answer_plan = []
    acc_action = []
    acc = []
    lab_action = []
    ans_action = []
    ans_positions = []
    acc_position = []

    for i, row in df.iterrows():
        res_plan = re.search(pattern_plan, row["answer"])

        if res_plan is not None:
            answer_plan.append(res_plan.group())
        else:
            answer_plan.append("")
        # label答案解析并且去除
        lab_act = row["label_norm_action"]
        lab_act_list = lab_act.split("\n")
        for act_min in lab_act_list:
            res_pos = re.search(pattern_position, act_min)
            if res_pos is not None:
                pos = res_pos.group(1)
                lab_act = lab_act.replace(pos, "")
        lab_action.append(lab_act)

        line_list = row["answer"].split("Action:\n")

        if len(line_list) == 2:
            ans_act = line_list[1]
            answer_action.append(ans_act)
            # 答案坐标解析，并且去除
            ans_act_list = ans_act.split("\n")
            positions = []
            for act_min in ans_act_list:
                res_pos = re.search(pattern_position, act_min)
                if res_pos is not None:
                    pos = res_pos.group(1)
                    positions.append(pos)
                    ans_act = ans_act.replace(pos, "")
            if ans_act.strip() == lab_act.strip():
                acc_action.append(1)
            else:
                acc_action.append(0)

            ans_action.append(ans_act)
            ans_positions.append(positions)
            label_positions = eval(row["norm_coordinate"])
            flag = []
            if len(positions) != 0:
                # print(positions)
                # print(label_positions)
                try:
                    for i, pos_single in enumerate(positions):
                        x, y = eval(pos_single)
                        x1, y1 = label_positions[i][0]
                        x2, y2 = label_positions[i][1]
                        if x >= x1 and x <= x2 and y >= y1 and y <= y2:
                            flag.append(1)
                        else:
                            flag.append(0)
                except BaseException:
                    pass
            elif label_positions == [[]]:
                flag.append(1)

            if flag == []:
                acc_position.append(0)
            else:
                acc_position.append(0 if 0 in flag else 1)
        else:
            answer_action.append("")
            ans_positions.append("")
            ans_action.append("")
            acc_action.append(0)
            acc_position.append(0)

        if acc_action[-1] == 1 and acc_position[-1] == 1:
            acc.append(1)
        else:
            acc.append(0)
            print("######################")
            print(row["answer"])
            print(row["label_norm_action"])

    df["answer_plan"] = answer_plan
    df["answer_action"] = answer_action
    df["lab_action"] = lab_action
    df["ans_action"] = ans_action
    df["ans_positions"] = ans_positions

    df["action_acc"] = acc_action
    df["position_acc"] = acc_position
    df["acc"] = acc

    df.to_csv(name)
    print(name)
    print(sum(acc_action) / len(acc_action))
    print(sum(acc_position) / len(acc_position))
    print(sum(acc) / len(acc))


def acc(name):
    df = pd.read_csv(name)
    pos = []
    pos_acc = []
    pattern = r"\(.*?\)"
    cnt = 0
    for i, row in df.iterrows():
        if isinstance(row["answer"], float):
            pos.append("")
            pos_acc.append(-1)
            continue

        res = re.findall(pattern, row["answer"])

        if len(res) == 2:
            if "x" in res[0] or "y" in res[0]:
                pos.append("")
                pos_acc.append(-1)
                continue
            x1 = res[0].split(",")[0].replace("(", "")
            y1 = res[0].split(",")[1].replace(")", "")

            x2 = res[1].split(",")[0].replace("(", "")
            y2 = res[1].split(",")[1].replace(")", "")

            x = (int(x1) + int(x2)) / 2000
            y = (int(y1) + int(y2)) / 2000

            pos.append([x, y])
            label_positions = eval(row["norm_coordinate"])
            if len(label_positions) >= 1 and len(label_positions[0]) >= 1:
                x1, y1 = label_positions[0][0]
                x2, y2 = label_positions[0][1]
                if x >= x1 and x <= x2 and y >= y1 and y <= y2:
                    pos_acc.append(1)
                    cnt += 1
                else:
                    pos_acc.append(0)
            else:
                pos_acc.append(-1)
        else:
            pos.append("")
            pos_acc.append(-1)

    df["pos"] = pos
    df["pos_acc"] = pos_acc
    print(cnt)
    df.to_csv(name)
    print(name)
    print(cnt / len(pos_acc))
    count_1 = 0
    count_0 = 0
    count_minus1 = 0
    for temp in pos_acc:
        if temp == 1:
            count_1 += 1
        elif temp == 0:
            count_0 += 1
        elif temp == -1:
            count_minus1 += 1
    print(count_1)
    print(count_0)
    print(count_minus1)
    print(count_1 / (count_1 + count_0))
    print(count_1 / (count_1 + count_0 + count_minus1))


def acc_box(name):
    df = pd.read_csv(name)
    pos = []
    pos_acc = []
    pattern = r"\(.*?\)"
    cnt = 0
    for i, row in df.iterrows():
        if isinstance(row["answer"], float):
            pos.append("")
            pos_acc.append(-1)
            continue

        # res = re.findall(pattern, row["answer"])
        # click(<ref></ref><box>[0.750,0.940][0.750,0.940]</box>)

        try:
            pos_str = row["answer"].split("<box>[")[1].split("]</box>")[0]
            pos1 = float(pos_str.split(",")[0].strip())
            pos2 = float(pos_str.split(",")[1].split("]")[0].strip())
            pos3 = float(pos_str.split(",")[1].split("[")[1].strip())
            pos4 = float(pos_str.split(",")[2].strip())

            x = (pos1 + pos3) / 2
            y = (pos2 + pos4) / 2

            pos.append([x, y])
            label_positions = eval(row["norm_coordinate"])
            if len(label_positions) >= 1 and len(label_positions[0]) >= 1:
                x1, y1 = label_positions[0][0]
                x2, y2 = label_positions[0][1]
                if x >= x1 and x <= x2 and y >= y1 and y <= y2:
                    pos_acc.append(1)
                    cnt += 1
                else:
                    pos_acc.append(0)
            else:
                pos_acc.append(-1)
        except BaseException:
            pos.append("")
            pos_acc.append(-1)

    df["pos"] = pos
    df["pos_acc"] = pos_acc
    print(cnt)
    df.to_csv(name)
    print(name)
    print(cnt / len(pos_acc))
    count_1 = 0
    count_0 = 0
    count_minus1 = 0
    for temp in pos_acc:
        if temp == 1:
            count_1 += 1
        elif temp == 0:
            count_0 += 1
        elif temp == -1:
            count_minus1 += 1

    print(count_1)
    print(count_0)
    print(count_minus1)
    print(count_1 / (count_1 + count_0))
    print(count_1 / (count_1 + count_0 + count_minus1))


# acc("grounding/1212-100-Qwen2-VL-7B-Instruct-test-ckpt1.csv")
acc_box("grounding/1213-100-qwen2_xiaoai_stage2_1212-test-ckpt10.csv")


# grounding/1212-100-Qwen2-VL-7B-Instruct-test-ckpt1.csv
# 233
# 108
# 244
# 0.6832844574780058
# 0.39829059829059826


# grounding/1213-100-qwen2_xiaoai_stage2_1212-test-ckpt10.csv
# 241
# 344
# 0
# 0.41196581196581195
# 0.41196581196581195
