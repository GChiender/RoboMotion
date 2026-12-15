"""Timing gate for a second synthetic task. No read of future camera exposures."""
def reserve(home,horizon):
    if (type(home)!=int or home<=0 or home%200 or type(horizon)!=int or
            horizon not in (900000,1200000) or home>horizon):raise ValueError('invalid home or contract')
    finish=2*home+3200
    return dict(home_ms=home,horizon_ms=horizon,forecast_ms=finish,observation_ms=3200,
        reserve_ms=10000,remaining_ms=horizon-home,slack_ms=horizon-finish-10000,
        dispatch=finish+10000<=horizon)
