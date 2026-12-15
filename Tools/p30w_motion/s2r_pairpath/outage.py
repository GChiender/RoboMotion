"""All profiles are observation challenges in a frozen offline simulator."""
SITES=('V701','V702','V704','V709','V718','V730')
CASES=('edge10','burst','front','both','rear','freeze')
def entry(profile,site):
    if profile not in CASES or site not in SITES:raise ValueError('unregistered profile or site')
    return profile
