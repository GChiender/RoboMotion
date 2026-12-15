def binding(c,review):
    return c['action_id'] in {a['id'] for a in review['replies']}
