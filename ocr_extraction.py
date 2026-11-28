import cv2
import pytesseract
import os

def extract_conversation(image_path):

    image = cv2.imread(image_path)

    if image is None:
        print("Error: Image not found!")
        return

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Resize image for better OCR accuracy
    gray = cv2.resize(
        gray, None,
        fx=2, fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    # Remove noise
    gray = cv2.bilateralFilter(gray, 9, 75, 75)

    # Apply thresholding
    processed = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]

    # Extract text
    text = pytesseract.image_to_string(
        processed,
        config="--oem 3 --psm 6"
    )

    # Clean extracted text
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    conversation = "\n".join(lines)

    # Save extracted conversation
    os.makedirs("output", exist_ok=True)

    with open("output/conversation.txt", "w",
              encoding="utf-8") as file:
        file.write(conversation)

    print("\nExtracted Conversation:\n")
    print(conversation)


if __name__ == "__main__":
    image_path = input("Enter screenshot path: ")
    extract_conversation(image_path)
