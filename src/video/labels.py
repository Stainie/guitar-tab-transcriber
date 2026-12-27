"""Names of the strings for the drawings."""


def string_labels(profile):
    """One label per string, string 0 first; the highest in lower case when another has its name, as in the tab."""
    labels = profile.string_names()
    if labels[-1] in labels[:-1]:
        labels[-1] = labels[-1].lower()
    return labels
