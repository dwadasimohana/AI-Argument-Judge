import re
import cv2
import easyocr

def extract_chat_conversation(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Image not found. Check the file path.")

    img_height, img_width, _ = image.shape
    reader = easyocr.Reader(['en'], gpu=False)
    results = reader.readtext(image)

    time_pattern = re.compile(r'^\d{1,2}[:.]\d{2}\s*(AM|PM|am|pm)?$')

    raw_blocks = []
    for (bbox, text, conf) in results:
        clean_text = text.strip()
        if conf < 0.4 or not clean_text:
            continue

        x_min = min(pt[0] for pt in bbox)
        x_max = max(pt[0] for pt in bbox)
        y_min = min(pt[1] for pt in bbox)
        y_max = max(pt[1] for pt in bbox)

        # Skip top group header (13%) and bottom input bar (92%)
        if y_min < img_height * 0.13 or y_max > img_height * 0.92:
            continue

        # Skip standalone timestamps and strip trailing timestamps
        if time_pattern.match(clean_text):
            continue
        clean_text = re.sub(r'\s+\d{1,2}[:.]\d{2}\s*(AM|PM|am|pm)?$', '', clean_text).strip()
        if not clean_text:
            continue

        raw_blocks.append({
            'x_min': x_min,
            'x_max': x_max,
            'y_min': y_min,
            'y_max': y_max,
            'text': clean_text
        })

    raw_blocks.sort(key=lambda b: b['y_min'])

    lines = []
    for block in raw_blocks:
        if lines and abs(block['y_min'] - lines[-1]['y_min']) < 15:
            if block['x_min'] < lines[-1]['x_min']:
                lines[-1]['text'] = block['text'] + " " + lines[-1]['text']
                lines[-1]['x_min'] = block['x_min']
            else:
                lines[-1]['text'] += " " + block['text']
            lines[-1]['y_max'] = max(lines[-1]['y_max'], block['y_max'])
        else:
            lines.append(dict(block))

    bubbles = []
    for line in lines:
        side = "Left" if line['x_min'] < (img_width * 0.25) else "Right"

        if (bubbles and 
            bubbles[-1]['side'] == side and 
            (line['y_min'] - bubbles[-1]['last_y_max']) < 25):

            bubbles[-1]['lines'].append(line)
            bubbles[-1]['last_y_max'] = line['y_max']
        else:
            bubbles.append({
                'side': side,
                'lines': [line],
                'last_y_max': line['y_max']
            })

    ignore_words = {"Guys", "Ha", "Naku", "Thankuu", "Yes", "No", "Ok", "Okay", "What", "Why", "How", "The", "This", "That", "I", "You", "We", "Bro"}
    conversation = []
    last_left_speaker = "Person A"

    for b in bubbles:
        b_lines = b['lines']

        if b['side'] == "Right":
            speaker = "You"
            actual_text = " ".join(l['text'] for l in b_lines)
        else:
            base_x = min(l['x_min'] for l in b_lines)
            indent_threshold = img_width * 0.012

            main_lines = []
            for l in b_lines:
                if (l['x_min'] - base_x) <= indent_threshold:
                    main_lines.append(l['text'])

            first_line = main_lines[0].strip(":,~") if main_lines else ""
            if (len(main_lines) > 1 and 
                first_line.isalpha() and 
                first_line[0].isupper() and 
                first_line not in ignore_words):

                speaker = first_line
                last_left_speaker = speaker
                actual_text = " ".join(main_lines[1:])
            else:
                speaker = last_left_speaker
                actual_text = " ".join(main_lines)

        if actual_text.strip():
            conversation.append({
                'speaker': speaker,
                'message': actual_text.strip()
            })

    return conversation
