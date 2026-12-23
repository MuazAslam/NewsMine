"""mrjob MapReduce jobs for NewsMine data preparation pipeline."""
from mrjob.job import MRJob


class MRTermCount(MRJob):
    """MapReduce for corpus-wide term frequency counts.

    Input: TSV lines of "news_id\\ttext"
    Output: (word, [total_count, doc_freq])
    """

    def mapper(self, _, line):
        parts = line.split("\t", 1)
        if len(parts) < 2:
            return
        text = parts[1]
        seen = set()
        for word in text.split():
            first = 1 if word not in seen else 0
            seen.add(word)
            yield word, [1, first]

    def combiner(self, word, values):
        total, doc = 0, 0
        for c, d in values:
            total += c
            doc += d
        yield word, [total, doc]

    def reducer(self, word, values):
        total, doc = 0, 0
        for c, d in values:
            total += c
            doc += d
        yield word, [total, doc]


class MRClickHistory(MRJob):
    """MapReduce for per-user ordered click histories.

    Input: TSV lines of "user_id\\tunix_time\\thistory\\timpressions"
    Output: (user_id, "space-separated ordered click list")
    """

    def mapper(self, _, line):
        parts = line.split("\t", 3)
        if len(parts) < 4:
            return
        user, t_str, history, impressions = parts
        t = int(t_str)

        if history:
            for i, nid in enumerate(history.split()):
                yield user, [-1, i, nid]

        for tok in impressions.split():
            nid, _, lab = tok.rpartition("-")
            if nid and lab == "1":
                yield user, [t, 0, nid]

    def reducer(self, user, values):
        seen, ordered = set(), []
        for entry in sorted(values):
            nid = entry[2]
            if nid not in seen:
                seen.add(nid)
                ordered.append(nid)
        yield user, " ".join(ordered)
