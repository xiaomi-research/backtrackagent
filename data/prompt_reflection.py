import re
import random

prompt_reflection = "反思：这并不是您第一次尝试生成下一步动作，之前尝试的下一步动作都失败了。以下是一些之前尝试的下一步动作：\n{next_action}\n请注意，您现在处于轨迹的中间阶段。首先，您需要分析当前状态、已完成的动作和任务，与之前尝试的下一步动作进行对比。接着，您需要生成一个与之前所有下一步动作都不同的新动作。"

prompt_judgment = "判断：请分析当前状态和已完成的动作，判断下一步动作是否有助于进一步完成任务。下一步动作为\n{next_action}\n最终判断：下一步动作是否有助于完成任务? (yes or no)"
prompt_judgment_drawbox = "判断：请分析当前状态和已完成的动作，判断下一步动作是否有助于进一步完成任务。下一步动作为\n{next_action}\n下一步动作造成的变化如下：<image>\n最终判断：下一步动作是否有助于完成任务? (yes or no)"


next_page_action_instruction = [
    "在这个屏幕上需要采取什么操作才能访问包含“{next_icons}”的部分？",
    "应该激活哪个按钮或链接以找到包含“{next_icons}”的页面？",
    "需要与哪个界面元素进行交互才能显示包含“{next_icons}”的页面？",
    "与这个页面的哪个部分互动才能到达关于“{next_icons}”的内容？",
    "要找到包含“{next_icons}”的页面，必须使用哪个控件？",
    "确定在这个屏幕上需要采取的操作以显示包含“{next_icons}”的页面。",
    "在这个界面上需要点击或滑动或输入什么才能访问包含“{next_icons}”的区域？",
    "要前进到显示“{next_icons}”的页面，你应该按下或滑动什么？",
    "确定导航至包含“{next_icons}”的页面的控件。",
    "选择必须激活的界面组件以找到 “{next_icons}”。",
    "在这个页面上执行哪个操作将带你到包含“{next_icons}”的部分？",
    "描述在这个屏幕上需要采取的步骤以找到包含“{next_icons}”的页面。",
    "哪个控件操作会引导你到展示“{next_icons}”的页面？",
    "在这个屏幕上什么手势会导致探索 “{next_icons}”？",
    "选择在这个页面上需要的互动以访问包含“{next_icons}”的详细部分。",
    "在这个界面上必须操作什么才能到达包含“{next_icons}”的页面？",
    "哪个控件必须点击以访问包含“{next_icons}”的页面？",
    "我需要按什么来找到包含“{next_icons}”的部分？",
    "通过与这个屏幕互动，我如何到达包含“{next_icons}”的页面？",
    "哪个按钮通向关于“{next_icons}”的内容？",
    "我应该点击哪里以导航到包含“{next_icons}”的页面？",
    "哪个动作会带我到包含“{next_icons}”的区域？",
    "我应该选择什么来到达包含“{next_icons}”的页面？",
    "哪个控件可以直接到包含“{next_icons}”的页面？",
    "如何访问展示“{next_icons}”的页面？",
    "我应该与哪个界面元素互动来找到 “{next_icons}”？",
    "如何到达放置“{next_icons}”的页面？",
    "这个界面的哪个部分通向 “{next_icons}”？",
    "必须操控什么才能看到包含“{next_icons}”的内容？",
    "我在哪里操作以揭示包含“{next_icons}”的页面？",
    "我应该执行什么操作以访问包含“{next_icons}”的页面？",
    "哪个手势到达展示“{next_icons}”的页面？",
    "我应该使用什么控制来导航到包含“{next_icons}”的页面？",
    "如何找到包含“{next_icons}”的页面？",
    "哪个控件操作揭示了包含“{next_icons}”的部分？"
]
app_name = "携程"
app_description_1 = [
    "携程App是一家中国在线旅行社，提供包括住宿预订、交通票务、打包旅游和企业旅行管理等旅行相关服务。携程拥有一个移动应用程序，允许用户在外出时预订航班、酒店、火车和其他旅行相关服务。该应用程序还提供旅行指南、评论和热门目的地的推荐。",
    "携程，一家领先的中国在线旅行社，提供诸如酒店预订、交通票务购买、组织旅游和企业旅行安排等服务。其移动应用程序便于预订机票、住宿、火车票等，同时还提供必要的旅行信息、评论和顶级旅行景点的推荐。",
    "作为中国一家著名的在线旅行服务提供商，携程提供全面的旅行解决方案，包括住宿预订、各种交通工具的票务服务、假日套餐和商务旅行管理。携程应用程序允许旅行者在外出时管理他们的旅行计划，提供预订航班和酒店的工具，以及为全球目的地提供见解和建议。",
    "携程作为一家多功能的中国在线旅行社，专注于提供预订住宿、购买交通票务、安排旅游包和管理企业旅行等服务。携程的移动应用程序使用户能够方便地直接通过智能手机预订旅行必需品，如航班和酒店，并提供热门旅游目的地的指南和评论。",
    "携程是一家历史悠久的中国在线旅行社，提供包括预订住宿、购买交通票、规划打包旅游和处理商务旅行在内的多种旅行服务。其移动应用程序旨在帮助用户轻松预订旅行，包括航班和酒店客房，并作为旅行建议、评论和目的地推荐的资源。",
    "作为一家全面的在线旅行社，携程提供包括预订住宿、交通票务、组织完整旅游和管理企业旅行需求在内的一系列服务。携程应用程序通过其预订航班和酒店的功能，加强了旅行计划，并为全球热门目的地提供宝贵的旅行指南和推荐。"
    ]
app_description = [
    "携程App，中国领先在线旅行社应用，提供包括酒店、机票在内的全方位旅行服务。",
    "你可以随时随地通过携程移动应用程序轻松预订酒店、机票和火车票。",
    "携程：为您提供从预订到旅行全过程的一站式服务解决方案。",
    "携程App让您能够便捷预订住宿和交通，简化您的旅行计划。",
    "享受携程提供的高效旅游预订体验，探索全球热门目的地。",
    "你可以使用携程预订国内外航班和酒店，发现旅行的无限可能。",
    "携程App，专业处理个人和企业旅行需求，确保旅程顺利。",
    "携程App有独家旅行服务，可享受顶级目的地的旅行指南和建议。",
    "携程，您的全球旅行规划专家，提供详尽的目的地信息和预订服务。",
    "携程应用程序：旅行的理想伴侣，随时为您服务。",
    "携程App为您提供方便快捷的机票、酒店和交通票务预订服务。",
    "携程，简化您的旅行计划，提供舒适的旅行体验。",
    "在携程移动应用中可以轻松管理您的旅行计划和预订。",
    "携程：集酒店、机票及旅游套餐预订于一体的服务平台。",
    "通过携程App预订旅行更加轻松，一应俱全的旅行服务。",
    "携程为您提供机票、酒店到旅游套餐的全面旅行服务。",
    "携程：让您快速获取全球旅游信息和预订服务，畅游世界。",
    "携程帮您体验最佳旅行规划和预订服务，确保旅行无忧。",
    "携程App助您轻松策划国内外旅行，提供全面的旅行信息和服务。",
    "携程提供便捷的旅游预订服务，涵盖全球热门和小众目的地。"
]


def process_html(html):
    # 初始化列表
    inputs = []
    icons = []
    bounds = []

    # 分割HTML内容为逐行处理
    lines = html.strip().split('\n')

    # 遍历每一行HTML
    for line in lines:

        # 处理输入框
        if '<input' in line:
            text_match = re.search(r'>\s*([^<>]+)\s*<', line)
            if text_match:  # 确保找到匹配项
                text = text_match.group(1).strip()
            else:
                text = None

            if text:
                inputs.append(text)
            else:
                inputs.append("空白输入框")

        # 处理可点击元素
        if 'clickable="true"' in line:
            text_match = re.search(r'>\s*([^<>]+)\s*<', line)
            if text_match:
                text = text_match.group(1).strip()
                if re.search("[\u4e00-\u9fa5]+", text):  # 检查是否包含汉字
                    icons.append(text)
                    continue

            alt_match = re.search(r'description="([^"]+)"', line)
            if alt_match:
                alt = alt_match.group(1).strip()
                if re.search("[\u4e00-\u9fa5]+", alt):
                    icons.append(alt)
                    continue

        # 处理可滚动元素
        if 'scrollable="true"' in line:
            bounds_match = re.search(r'bounds="(\[[0-9]+,[0-9]+\]\[[0-9]+,[0-9]+\])"', line)
            if bounds_match:  # 确保找到匹配项
                bounds_text = bounds_match.group(1).strip()
                bounds.append(bounds_text)

    # 函数结束后返回结果
    return inputs, icons, bounds


def format_description(inputs, icons):
    # 描述输入框
    inputs_desc = f"该页面包含以下输入框：{'，'.join(inputs)}。" if inputs else "该页面没有输入框。"

    # 描述可点击元素
    icons_desc = f"可点击的控件包括：{'，'.join(icons)}。" if icons else "此页面上没有可点击的控件。"

    # 组合所有描述
    full_description = f"{inputs_desc}{icons_desc}"
    return full_description


def sample_elements(inputs, icons, number=1):
    combined_list = inputs + icons

    # If the combined list is smaller than the required number of samples, return the whole list
    if len(combined_list) <= number:
        return combined_list

    # Otherwise, randomly sample 'number' elements from the combined list
    return random.sample(combined_list, number)


def generate_task1_output(app_name, app_description, icons_intro, icon):
    """
    Generate a description based on the provided template.

    :param intro: String containing the introduction to the app
    :param app_name: String containing the name of the app
    :param description: String describing what the app does
    :param icons: String describing the controllable icons in the app
    :return: A string containing the formatted description
    """
    return f"这是{app_name}应用的一个页面。{app_description}{icons_intro}: {icon}"


def generate_task2_input(instruction):
    """
       Generate a description based on the provided template.

       :param intro: String containing the introduction to the app
       :param app_name: String containing the name of the app
       :param description: String describing what the app does
       :param icons: String describing the controllable icons in the app
       :return: A string containing the formatted description
       """
    return f"{instruction}"


def generate_task1_input(instruction):

    return f"{instruction}"


if __name__ == "__main__":
    html1_path = 'dumpsys_output.txt'
    html2_path = 'html.txt'
    with open(html1_path, 'r', encoding='utf-8') as file:
        html1_content = file.read()
    with open(html2_path, 'r', encoding='utf-8') as file:
        html2_content = file.read()
    # print(process_html(html1_content))
    for i in range(1, 5):
        inputs, icons, bounds = process_html(html1_content)
        inputs2, icons2, bounds2 = process_html(html2_content)
        input1 = generate_task1_input(random.choice(page_description_instruction))
        output1 = generate_task1_output(app_name, random.choice(app_description),
                                        random.choice(icons_intro),
                                        format_description(inputs, icons))
        input2 = generate_task2_input(random.choice(next_page_action_instruction).format(
            next_icons=', '.join(sample_elements(inputs2, icons2))))
        output2 = "由动作历史生成。"
        print("[task1]: ")
        print("Q: ", input1)
        print("Ans: ", output1)
        print("[task2]: ")
        print("Q: ", input2)
        print("Ans: ", output2)
