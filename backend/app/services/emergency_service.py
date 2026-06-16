from typing import List, Dict, Any

HOTLINES = [
    {"number": "108", "label": "Medical Emergency / Ambulance"},
    {"number": "102", "label": "Ambulance Service"},
    {"number": "9152987821", "label": "iCall Mental Health"},
    {"number": "1800-599-0019", "label": "Vandrevala Foundation (24x7)"},
    {"number": "14416", "label": "NIMHANS Helpline"},
]

SERVICES: Dict[str, List[Dict[str, Any]]] = {
    "hospitals": [
        {"id": 1, "name": "Apollo Hospitals", "type": "Multi-specialty Hospital", "distance": "2.3 km",
         "rating": 4.8, "address": "MG Road, Bangalore – 560001", "phone": "+91 80 2692 2222",
         "open_now": True, "emergency": True, "specialties": ["Cardiology", "Neurology", "Emergency Care"]},
        {"id": 2, "name": "Manipal Hospitals", "type": "Private Hospital", "distance": "3.7 km",
         "rating": 4.6, "address": "HAL Airport Road, Bangalore – 560017", "phone": "+91 80 2502 4444",
         "open_now": True, "emergency": True, "specialties": ["Orthopaedics", "Gastroenterology", "Trauma"]},
        {"id": 3, "name": "Government General Hospital", "type": "Government Hospital", "distance": "1.8 km",
         "rating": 4.2, "address": "KR Road, Bangalore – 560002", "phone": "+91 80 2670 1150",
         "open_now": True, "emergency": True, "specialties": ["General Medicine", "Paediatrics", "Surgery"]},
    ],
    "clinics": [
        {"id": 4, "name": "Dr. Sharma Family Clinic", "type": "Family Medicine", "distance": "0.8 km",
         "rating": 4.5, "address": "Indiranagar, Bangalore – 560038", "phone": "+91 98450 12345",
         "open_now": True, "emergency": False, "specialties": ["General Practice", "Preventive Care"]},
        {"id": 5, "name": "LifeCare Medical Center", "type": "Multi-specialty Clinic", "distance": "1.2 km",
         "rating": 4.4, "address": "Koramangala, Bangalore – 560034", "phone": "+91 80 4112 3456",
         "open_now": False, "emergency": False, "specialties": ["Dermatology", "ENT", "Gynaecology"]},
    ],
    "mental": [
        {"id": 6, "name": "Mindful Wellness Center", "type": "Mental Health Clinic", "distance": "2.1 km",
         "rating": 4.7, "address": "Jayanagar, Bangalore – 560041", "phone": "+91 80 2663 7890",
         "open_now": True, "emergency": True, "specialties": ["Psychiatry", "Counselling", "CBT"]},
        {"id": 7, "name": "NIMHANS", "type": "National Institute of Mental Health", "distance": "5.0 km",
         "rating": 4.9, "address": "Hosur Road, Bangalore – 560029", "phone": "+91 80 2699 5000",
         "open_now": True, "emergency": True, "specialties": ["Psychiatry", "Neuroscience", "De-addiction"]},
    ],
    "ayurveda": [
        {"id": 8, "name": "Kairali Ayurvedic Center", "type": "Ayurvedic Hospital", "distance": "2.8 km",
         "rating": 4.5, "address": "Malleshwaram, Bangalore – 560003", "phone": "+91 80 2334 4567",
         "open_now": True, "emergency": False, "specialties": ["Panchakarma", "Herbal Medicine", "Yoga"]},
    ],
    "pharmacy": [
        {"id": 9, "name": "Apollo Pharmacy", "type": "24/7 Pharmacy", "distance": "0.5 km",
         "rating": 4.2, "address": "Commercial Street, Bangalore – 560001", "phone": "+91 80 6712 3456",
         "open_now": True, "emergency": True, "specialties": ["Prescription", "OTC", "Health Products"]},
    ],
}


def get_services(service_type: str, query: str = "") -> List[Dict[str, Any]]:
    services = SERVICES.get(service_type, [])
    if query:
        q = query.lower()
        services = [s for s in services if q in s["name"].lower() or q in s["address"].lower()]
    return services


def get_hotlines():
    return HOTLINES
