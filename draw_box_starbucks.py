# 范围计算2
import re
import pandas as pd
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image


def display_image_with_annotations(image_path, generate_action, target_action, save_path, flag):
    # 打开图像文件
    image = Image.open(image_path)
    fig, ax = plt.subplots()
    width, height = image.size
    ax.imshow(image)

    if flag == 0:
        flag_str = "wrong.png"
    else:
        flag_str = "true.png"

    try:

        bounds1 = generate_action.split("Action:\n")[1]
        bounds1 = bounds1.split("[")[1].split("]")[0]
        x1 = int(float(bounds1.split(',')[0]) * width)
        y1 = int(float(bounds1.split(',')[1]) * height)
        # rect1 = patches.Rectangle((x1, y1), 5, 5, linewidth=5, edgecolor='r', facecolor='none')
        rect1 = patches.Circle((x1, y1), 20, edgecolor='black', facecolor='red')
        ax.add_patch(rect1)

        bounds2 = target_action.split("[")[1].split("]")[0]
        x3 = int(float(bounds2.split(',')[0]) * width)
        y3 = int(float(bounds2.split(',')[1]) * height)
        # rect2 = patches.Rectangle((x3, y3),  5, 5, linewidth=5, edgecolor='b', facecolor='none')
        rect2 = patches.Circle((x3, y3), 20, edgecolor='black', facecolor='blue')
        ax.add_patch(rect2)

        final_path = save_path + image_path.split("/")[-1].split(".png")[0] + flag_str
        # 存储
        plt.savefig(final_path)
        # 显示图像和标注
        # plt.show()
    except BaseException:
        print(image)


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
            print(row["picture"])
            print(row["answer"])
            print(row["label_norm_action"])

        draw_dir = "sample/" + name.split("/")[1].split("-")[1] + "/"
        os.makedirs(draw_dir, mode=511, exist_ok=True)
        image_path = "Starbucks_multi_test/" + row["picture"]
        display_image_with_annotations(image_path,  row["answer"], row["label_norm_action"], draw_dir, acc[-1])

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


# agent_acc("result/MobileVLM_1203_stage3_stage1c3300_withPlan-test-ckpt710.csv")
# agent_acc("result/coffee_stage3_train_1202_stage1c7224_withPlan-test-ckpt830.csv")
# agent_acc("result/MobileVLM_1205_stage3_stage1c3300_ActionSpace_withPlan-test-ckpte1.csv")
# agent_acc("test/image-qwen2_just_stage2_1212-test-ckpt6.csv")
agent_acc("test/image-qwen2_xiaoai_stage2_1212-test-ckpt10.csv")
# agent_acc("test/MobileVLM_1203_stage3_stage1c3300_withPlan-test-ckpt710.csv")
# agent_acc("test/image-qwen2_just_stage2_1212-test-ckpt10.csv")

# test/image-qwen2_just_stage2_1212-test-ckpt5.csv
# 0.8481012658227848
# 0.710126582278481
# 0.6860759493670886


# test/image-qwen2_just_stage2_1212-test-ckpt4.csv
# 0.8455696202531645
# 0.710126582278481
# 0.6924050632911393

# test/image-qwen2_xiaoai_stage2_1212-test-ckpt4.csv
# 0.8341772151898734
# 0.4582278481012658
# 0.4544303797468354


# test/image-qwen2_xiaoai_stage2_1212-test-ckpt10.csv
# 0.8493670886075949
# 0.49493670886075947
# 0.48227848101265824


# result/coffee_stage3_train_1202_stage1c7224_withPlan-test-ckpt830.csv
# 0.9050632911392406
# 0.4936708860759494
# 0.4772151898734177

# result/MobileVLM_1205_stage3_stage1c3300_ActionSpace_withPlan-test-ckpte10.csv
# 0.8202531645569621
# 0.7481012658227848
# 0.7088607594936709

# result/MobileVLM_1205_stage3_stage1c3300_ActionSpace_withPlan-test-ckpte9.csv
# 0.810126582278481
# 0.7443037974683544
# 0.7063291139240506

# result/MobileVLM_1205_stage3_stage1c3300_ActionSpace_withPlan-test-ckpte8.csv
# 0.8088607594936709
# 0.7113924050632912
# 0.6772151898734177

# result/MobileVLM_1205_stage3_stage1c3300_ActionSpace_withPlan-test-ckpte7.csv
# 0.8050632911392405
# 0.6886075949367089
# 0.6531645569620254

# result/MobileVLM_1205_stage3_stage1c3300_ActionSpace_withPlan-test-ckpte6.csv
# 0.8088607594936709
# 0.7139240506329114
# 0.6746835443037975

# result/MobileVLM_1205_stage3_stage1c3300_ActionSpace_withPlan-test-ckpte5.csv
# 0.7924050632911392
# 0.6962025316455697
# 0.6683544303797468

# result/MobileVLM_1205_stage3_stage1c3300_ActionSpace_withPlan-test-ckpte4.csv
# 0.8113924050632911
# 0.6822784810126582
# 0.6569620253164556

# result/MobileVLM_1205_stage3_stage1c3300_ActionSpace_withPlan-test-ckpte3.csv
# 0.7632911392405063
# 0.6544303797468355
# 0.6063291139240506

# result/MobileVLM_1205_stage3_stage1c3300_ActionSpace_withPlan-test-ckpte2.csv
# 0.7873417721518987
# 0.6797468354430379
# 0.6481012658227848

# result/MobileVLM_1205_stage3_stage1c3300_ActionSpace_withPlan-test-ckpte1.csv
# 0.7759493670886076
# 0.6670886075949367
# 0.6227848101265823
