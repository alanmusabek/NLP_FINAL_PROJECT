from inference import analyze_review
import pandas as pd
from haversine import haversine
import numpy as np

restaurants = [
    {
        "id": 2,
        "name": "Bella Italia",
        "lat": 40.7128,
        "lon": -74.0060,
        "reviews": [
            "Delicious pasta and great wine!",
            "Waiter was slow but food was good.",
            "Beautiful decor but noisy."
        ]
    },
    {
        "id": 3,
        "name": "Green Bistro",
        "lat": 40.7200,
        "lon": -74.0100,
        "reviews": [
            "Fresh salad, friendly staff! Awesome stake",
            "Cute place, clean and calm.",
            "Awesome cervice and great waiters."
        ]
    },
    {
        "id": 1,
        "name": "Sushi Restaurant",
        "lat": 46.7200,
        "lon": -84.0100,
        "reviews": [
            "Horrible, the food was disgusting, I puked a lot",
            "Very dirty restaurant, nobody cleans.",
            "Rude workers, bad service, rude manager"
        ]
    }
]

user_location = (40.7100, -74.0050)  # (lat, lon)

def process_restaurant(restaurant):
    scores = {"food": [], "interior": [], "service": []}
    for rev in restaurant["reviews"]:
        s = analyze_review(rev)
        scores["food"].append(s["food"])
        scores["interior"].append(s["interior"])
        scores["service"].append(s["service"])
    
    avg_food = np.mean(scores["food"]) if scores["food"] else 0.5
    avg_interior = np.mean(scores["interior"]) if scores["interior"] else 0.5
    avg_service = np.mean(scores["service"]) if scores["service"] else 0.5
    
    rest_loc = (restaurant["lat"], restaurant["lon"])
    distance_km = haversine(user_location, rest_loc, unit='km')
    
    positivity = (avg_food + avg_interior + avg_service) / 3
    review_boost = min(len(restaurant["reviews"]) / 10, 1.0)
    composite_score = (positivity * 0.8) + (review_boost * 0.2)
    
    return {
        "name": restaurant["name"],
        "distance_km": round(distance_km, 2),
        "avg_food": round(avg_food, 3),
        "avg_interior": round(avg_interior, 3),
        "avg_service": round(avg_service, 3),
        "total_reviews": len(restaurant["reviews"]),
        "score": composite_score
    }

# Process and display
results = [process_restaurant(r) for r in restaurants]
results.sort(key=lambda x: x["score"], reverse=True)

print("\nRecommended Restaurants:\n")
for r in results:
    print(f"Name: {r['name']}")
    print(f"  Score: {r['score']:.3f} | Distance: {r['distance_km']} km")
    print(f"  Food: {r['avg_food']}, Interior: {r['avg_interior']}, Service: {r['avg_service']}")
    print(f"  Reviews: {r['total_reviews']}\n")