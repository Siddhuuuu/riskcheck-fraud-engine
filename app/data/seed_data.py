from typing import Dict, List, Tuple

MERCHANT_NAMES: List[str] = [
    "Sharma Electronics", "Gupta Fashions", "Reddy Mobile Store", "Patel Groceries", "Jain Supermart",
    "Singh & Sons Traders", "Kumar Jewellers", "Verma Appliances", "Agarwal Sweets", "Das Booksellers",
    "Mukherjee Textiles", "Yadav Dairy", "Rao Enterprises", "Chauhan Hardware", "Mishra Pharmacy",
    "Joshi Electronics", "Nair Spices", "Menon Handlooms", "Deshmukh Electronics", "Kulkarni Garments",
    "Bhatia Sports", "Kaur Cosmetics", "Tiwari Stationary", "Dixit Computers", "Pandey Retail",
    "Garg Traders", "Bansal Fashions", "Srivastava Gadgets", "Ghosh Mart", "Chatterjee Electronics",
    "Bose Communications", "Sen Books", "Nath Handcrafts", "Sinha Retail", "Dubey Mobiles",
    "Thakur Apparel", "Chowdhury Supermarket", "Shah Traders", "Mehta Electronics", "Desai Fashions",
    "Kapadia Stores", "Rana Sporting Goods", "Kapoor Lifestyle", "Malhotra Traders", "Ahuja Electronics",
    "Chopra Garments", "Tandon Superstore", "Suri Gadgets", "Arora Fashions", "Bhardwaj General Store",
    "Dutta Electronics", "Halder Sweets", "Basu Retail", "Banerjee Mobiles", "Pillai Store",
    "Iyer Electronics", "Venkatesh Traders", "Gowda Groceries", "Hegde Retail", "Shetty Electronics"
]

CITIES: Dict[str, List[str]] = {
    "Tier1": ["Mumbai", "Delhi", "Bangalore", "Chennai", "Hyderabad", "Kolkata", "Pune", "Ahmedabad"],
    "Tier2": ["Jaipur", "Lucknow", "Kochi", "Chandigarh", "Indore", "Nagpur", "Bhopal", "Visakhapatnam", "Coimbatore", "Vadodara",
              "Patna", "Ludhiana", "Agra", "Nashik", "Faridabad", "Meerut", "Rajkot", "Kalyan-Dombivli", "Vasai-Virar", "Varanasi"],
    "Tier3": ["Allahabad", "Amritsar", "Jabalpur", "Raipur", "Kota", "Guwahati", "Solapur", "Hubli-Dharwad", "Mysore", "Tiruchirappalli",
              "Bareilly", "Aligarh", "Tiruppur", "Moradabad", "Jalandhar", "Bhubaneswar", "Salem", "Warangal", "Mira-Bhayandar", "Thiruvananthapuram",
              "Bhiwandi", "Saharanpur", "Guntur", "Amravati", "Bikaner", "Noida", "Jamshedpur", "Bhilai", "Cuttack", "Firozabad",
              "Kochi", "Nellore", "Bhavnagar", "Dehradun", "Durgapur", "Asansol", "Rourkela", "Nanded", "Kolhapur", "Ajmer",
              "Akola", "Gulbarga", "Jamnagar", "Ujjain", "Loni", "Siliguri", "Jhansi", "Ulhasnagar", "Jammu", "Sangli-Miraj-Kupwad",
              "Mangalore", "Erode", "Belgaum", "Ambattur", "Tirunelveli", "Malegaon", "Gaya", "Jalgaon", "Udaipur", "Maheshtala"]
}

PINCODES: Dict[str, Tuple[int, int]] = {
    "Tier1": (110001, 600000),
    "Tier2": (201301, 800000),
    "Tier3": (100000, 999999)
}

DELIVERY_PARTNERS: List[str] = [
    "Delhivery",
    "BlueDart",
    "DTDC",
    "Ecom Express",
    "Shadowfax",
    "XpressBees",
    "Amazon Shipping",
    "Ekart Logistics"
]

UPI_VPA_PATTERNS: List[str] = [
    "{name}@okaxis",
    "{name}@ybl",
    "{name}@paytm",
    "{name}@ibl",
    "{name}@okicici",
    "{name}@okhdfcbank",
    "{name}@oksbi",
    "{phone}@ybl",
    "{phone}@paytm",
    "{phone}@okaxis"
]

IP_ADDRESS_RANGES: List[str] = [
    "14.139.{}.{}", "49.206.{}.{}", "103.21.{}.{}", "106.193.{}.{}",
    "117.192.{}.{}", "122.160.{}.{}", "157.47.{}.{}", "223.236.{}.{}"
]

DEVICE_FINGERPRINT_PATTERNS: List[Dict[str, List[str]]] = [
    {"os": ["Windows 10", "Windows 11"], "browser": ["Chrome", "Edge", "Firefox"], "type": ["Desktop"]},
    {"os": ["macOS"], "browser": ["Chrome", "Safari"], "type": ["Desktop"]},
    {"os": ["Android"], "browser": ["Chrome", "Samsung Internet"], "type": ["Mobile"]},
    {"os": ["iOS"], "browser": ["Safari"], "type": ["Mobile"]}
]

CATEGORY_PRICE_RANGES: Dict[str, Tuple[int, int]] = {
    "Electronics": (2000, 80000),
    "Fashion": (300, 5000),
    "Home & Kitchen": (500, 15000),
    "Beauty & Personal Care": (200, 3000),
    "Books": (150, 2000),
    "Sports & Fitness": (400, 10000),
    "Toys & Baby": (300, 5000),
    "Groceries": (100, 2000),
    "Automotive": (500, 20000),
    "Health & Wellness": (200, 5000)
}

FESTIVALS: List[Dict[str, str]] = [
    {"name": "Diwali", "month": "October", "type": "Sale"},
    {"name": "Dussehra", "month": "October", "type": "Sale"},
    {"name": "Holi", "month": "March", "type": "Sale"},
    {"name": "Raksha Bandhan", "month": "August", "type": "Sale"},
    {"name": "Independence Day", "month": "August", "type": "Sale"},
    {"name": "Republic Day", "month": "January", "type": "Sale"},
    {"name": "Christmas", "month": "December", "type": "Sale"},
    {"name": "Eid", "month": "April", "type": "Sale"},
    {"name": "Navratri", "month": "September", "type": "Sale"},
    {"name": "Pongal/Makar Sankranti", "month": "January", "type": "Sale"}
]

REASON_CODE_EVIDENCE: Dict[str, List[str]] = {
    "fraudulent_transaction": [
        "Customer signed delivery receipt",
        "OTP verification successful",
        "IP address matches customer's billing address",
        "Device fingerprint matches previous successful orders",
        "Positive AVS response"
    ],
    "item_not_received": [
        "Proof of delivery from {delivery_partner}",
        "Delivery GPS coordinates matching customer address",
        "Photograph of package at doorstep",
        "Customer confirmation email/chat",
        "Tracking history showing 'Delivered'"
    ],
    "item_significantly_not_as_described": [
        "Original item listing showing exact specifications",
        "Quality check report before shipping",
        "Photograph of item before shipping",
        "Manufacturer warranty card details",
        "Unboxing video provided by customer shows tampering"
    ],
    "duplicate_processing": [
        "Transaction logs showing single capture",
        "Customer account ledger",
        "Acquirer ARN for the single valid transaction"
    ],
    "subscription_canceled": [
        "Terms and conditions accepted during checkout",
        "Cancellation policy",
        "Server logs showing cancellation date after billing cycle",
        "Usage logs showing service was utilized"
    ]
}
