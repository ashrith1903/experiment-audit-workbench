"""
Named SQL query constants for metric calculations.
Keeping queries as module-level constants makes them reviewable by analysts
and prevents logic from being scattered across Python code.
"""

ASSIGNMENT_COUNTS = """
    SELECT variant, COUNT(*) AS n
    FROM assignments
    GROUP BY variant
    ORDER BY variant
"""

FUNNEL_BY_VARIANT = """
    SELECT
        a.variant,
        COUNT(DISTINCT a.user_id)                                              AS users,
        COUNT(DISTINCT CASE WHEN e.event_type = 'page_view'        THEN e.user_id END) AS page_views,
        COUNT(DISTINCT CASE WHEN e.event_type = 'add_to_cart'      THEN e.user_id END) AS add_to_cart,
        COUNT(DISTINCT CASE WHEN e.event_type = 'checkout_started' THEN e.user_id END) AS checkout_started,
        COUNT(DISTINCT CASE WHEN e.event_type = 'purchase'         THEN e.user_id END) AS purchases
    FROM assignments a
    LEFT JOIN events e ON a.user_id = e.user_id
    GROUP BY a.variant
    ORDER BY a.variant
"""

REVENUE_PER_USER = """
    SELECT
        a.variant,
        COUNT(DISTINCT a.user_id)                                                               AS users,
        COALESCE(SUM(CAST(json_extract(e.metadata_json, '$.revenue') AS REAL)), 0)              AS total_revenue,
        COALESCE(SUM(CAST(json_extract(e.metadata_json, '$.revenue') AS REAL)), 0)
            / COUNT(DISTINCT a.user_id)                                                         AS revenue_per_user
    FROM assignments a
    LEFT JOIN events e ON a.user_id = e.user_id AND e.event_type = 'purchase'
    GROUP BY a.variant
    ORDER BY a.variant
"""

PURCHASES_BY_USER = """
    SELECT
        a.user_id,
        a.variant,
        a.pre_experiment_purchases,
        CASE WHEN p.user_id IS NOT NULL THEN 1 ELSE 0 END AS converted,
        COALESCE(p.revenue, 0.0)                           AS revenue
    FROM assignments a
    LEFT JOIN (
        SELECT user_id,
               SUM(CAST(json_extract(metadata_json, '$.revenue') AS REAL)) AS revenue
        FROM events
        WHERE event_type = 'purchase'
        GROUP BY user_id
    ) p ON a.user_id = p.user_id
"""

SEGMENT_CONVERSION = """
    SELECT
        a.variant,
        u.user_tier,
        COUNT(DISTINCT a.user_id)                                                               AS users,
        COUNT(DISTINCT CASE WHEN e.event_type = 'purchase' THEN e.user_id END)                 AS purchasers,
        CAST(COUNT(DISTINCT CASE WHEN e.event_type = 'purchase' THEN e.user_id END) AS REAL)
            / COUNT(DISTINCT a.user_id)                                                         AS conversion_rate
    FROM assignments a
    JOIN users u ON a.user_id = u.user_id
    LEFT JOIN events e ON a.user_id = e.user_id
    GROUP BY a.variant, u.user_tier
    ORDER BY u.user_tier, a.variant
"""

PRE_EXPERIMENT_BALANCE = """
    SELECT
        variant,
        AVG(pre_experiment_purchases)  AS mean_pre_purchases,
        COUNT(*)                       AS n
    FROM assignments
    GROUP BY variant
    ORDER BY variant
"""
