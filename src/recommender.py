def recommend_posture(posture_label):
    tips = {
        "Back": "Great posture! Keep a pillow under your knees to maintain spine alignment.",
        "Side": "Try placing a pillow between your knees to reduce hip strain.",
        "Stomach": "This posture may strain your neck and spine. Try switching to side sleeping."
    }
    return tips.get(posture_label, "Maintain a natural spine curve for best sleep comfort.")

def food_recommendation():
    return [
        "Eat a light dinner at least 2–3 hours before bed.",
        "Avoid caffeine and spicy food late in the day.",
        "Include sleep-promoting foods like almonds, kiwi, and warm milk.",
        "Limit sugar and alcohol before bedtime.",
        "Stay hydrated but avoid excess fluids before sleep to prevent night-time bathroom trips."
    ]
