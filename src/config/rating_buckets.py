# =====================================================
# BUCKET CONFIGURATION
# =====================================================
BUCKET_VERSION = 3

# =====================================================
# ARTIFACT DIRECTORY
# =====================================================

ARTIFACT_DIR = f"artifacts_{BUCKET_VERSION}bucket"

# =====================================================
# 3-BUCKET CONFIGURATION
# =====================================================
RATING_BUCKET_MAP_3 = {

            # High Grade
            'AA': 'High_Grade',
            'AA-': 'High_Grade',

            'A+': 'High_Grade',
            'A': 'High_Grade',
            'A-': 'High_Grade',

            # Medium Grade
            'BBB+': 'Medium_Grade',
            'BBB': 'Medium_Grade',
            'BBB-': 'Medium_Grade',

            # Speculative Grade
            'BB+': 'Speculative_Grade',
            'BB': 'Speculative_Grade',
            'BB-': 'Speculative_Grade',

            'B+': 'Speculative_Grade',
            'B': 'Speculative_Grade',
            'B-': 'Speculative_Grade'
        }

# =====================================================
# 4-BUCKET CONFIGURATION
# =====================================================
# RATING_BUCKET_MAP_4 = {

#     # High Grade
#     'AA': 'High_Grade',
#     'AA-': 'High_Grade',

#     'A+': 'High_Grade',
#     'A': 'High_Grade',
#     'A-': 'High_Grade',

#     # Medium Grade
#     'BBB+': 'Medium_Grade',
#     'BBB': 'Medium_Grade',
#     'BBB-': 'Medium_Grade',

#     # Low Grade
#     'BB+': 'Low_Grade',
#     'BB': 'Low_Grade',
#     'BB-': 'Low_Grade',

#     # Speculative Grade
#     'B+': 'Speculative_Grade',
#     'B': 'Speculative_Grade',
#     'B-': 'Speculative_Grade'
# }

# =====================================================
# 4-BUCKET STRATEGY (BALANCED + MORE SEPARABLE)
# =====================================================

RATING_BUCKET_MAP_4 = {

    # =================================================
    # HIGH GRADE
    # =================================================
    # Strongest companies
    # Usually easiest to separate

    "AA": "High_Grade",
    "AA-": "High_Grade",
    "A+": "High_Grade",

    # =================================================
    # UPPER_MEDIUM_GRADE
    # =================================================
    # Still strong investment-grade
    # Financially closer to each other

    "A": "Upper_Medium_Grade",
    "A-": "Upper_Medium_Grade",

    # =================================================
    # LOWER_MEDIUM_GRADE
    # =================================================
    # BBB range often overlaps heavily

    "BBB+": "Lower_Medium_Grade",
    "BBB": "Lower_Medium_Grade",
    "BBB-": "Lower_Medium_Grade",

    # =================================================
    # SPECULATIVE_GRADE
    # =================================================
    # High-risk / non-investment-grade

    "BB+": "Speculative_Grade",
    "BB": "Speculative_Grade",
    "BB-": "Speculative_Grade",
    "B+": "Speculative_Grade",
    "B": "Speculative_Grade",
    "B-": "Speculative_Grade",
}
# =====================================================
# RATING BUCKET MAP
# =====================================================

RATING_BUCKET_MAP = RATING_BUCKET_MAP_4 if BUCKET_VERSION == 4 else RATING_BUCKET_MAP_3