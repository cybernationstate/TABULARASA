def should_grow(utilization, interference, utilization_limit=.85, interference_limit=.05):
    if not all(0 <= x <= 1 for x in (utilization, interference, utilization_limit, interference_limit)):
        raise ValueError('metrics and thresholds must be fractions')
    return utilization >= utilization_limit or interference > interference_limit
