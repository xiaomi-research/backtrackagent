# 范围计算3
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

    df["answer_plan"] = answer_plan
    df["answer_action"] = answer_action
    df["lab_action"] = lab_action
    df["ans_action"] = ans_action
    df["ans_positions"] = ans_positions

    df["action_acc"] = acc_action
    df["position_acc"] = acc_position
    df["acc"] = acc

    df.to_csv(name)
    print(len(acc))
    print(name)
    print(sum(acc_action) / len(acc_action))
    print(sum(acc_position) / len(acc_position))
    print(sum(acc) / len(acc))


# agent_acc("test/resize-full-train_xiaoai_single_norm_1115-resize-1e-5-test-ckpt10.csv")
agent_acc("test/image-qwen2_commone06s1_coffees2_size2408_minlei_1224-test-ckpt10.csv")
agent_acc("test/image-qwen2_commone06s1_coffees2_size2408_minlei_1224-test-ckpt9.csv")
agent_acc("test/image-qwen2_commone06s1_coffees2_size2408_minlei_1224-test-ckpt8.csv")
agent_acc("test/image-qwen2_commone06s1_coffees2_size2408_minlei_1224-test-ckpt7.csv")
agent_acc("test/image-qwen2_commone06s1_coffees2_size2408_minlei_1224-test-ckpt6.csv")

agent_acc("test/image-qwen2_commone06s1_coffees2_size2408_minlei_1224-test-ckpt5.csv")
agent_acc("test/image-qwen2_commone06s1_coffees2_size2408_minlei_1224-test-ckpt4.csv")
agent_acc("test/image-qwen2_commone06s1_coffees2_size2408_minlei_1224-test-ckpt3.csv")
agent_acc("test/image-qwen2_commone06s1_coffees2_size2408_minlei_1224-test-ckpt2.csv")
agent_acc("test/image-qwen2_commone06s1_coffees2_size2408_minlei_1224-test-ckpt1.csv")
# test/resize-full-train_xiaoai_single_norm_1115-resize-1e-5-test-ckpt10.csv
# 0.8962025316455696
# 0.8253164556962025
# 0.7987341772151899
