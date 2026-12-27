"""Keep finite action identities across visits within one standalone search."""

from dataclasses import dataclass, field


@dataclass
class OfferHistory:
    """The context includes the parent, permission chart and remaining request."""

    submitted: dict = field(default_factory=dict)

    def untried(self, context, ordered, count):
        previous = self.submitted.get(context, set())
        return [int(i) for i in ordered if i not in previous][:count]

    def record(self, context, offers):
        self.submitted.setdefault(context, set()).update(
            item['probe_index'] for item in offers if 'probe_index' in item)


def correction_places(order, identities, count):
    """Select only distinct feasible physical inputs. Never refill by resampling."""
    selected, seen = [], {None}
    for index in order:
        identity = identities[index]
        if identity not in seen:
            selected.append(int(index))
            seen.add(identity)
            if len(selected) == count:
                break
    return selected
