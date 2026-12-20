import numpy as np
from numba import njit

DAY = 86400
TOP = 100
# Порядок столбцов совпадает со схемой модели. Время в секундах.
ITEM = [
    "views",
    "favorites",
    "messages",
    "views_1h",
    "events_6h",
    "events_24h",
    "events_3d",
    "messages_24h",
    "favorites_24h",
    "users",
    "last_age",
    "first_age",
    "msg_rate",
    "favorite_rate",
    "trend",
    "popularity",
]
PAIR = [
    "seen",
    "saved",
    "contact",
    "last_user_age",
    "first_user_age",
    "last_event_order",
    "views_day",
    "views_6h",
    "anchor_shared",
    "shared_weight",
    "shared_messages",
    "shared_favorites",
    "other_shared",
    "other_msgs",
    "quick_transitions",
    "after_anchor",
]
CONTEXT = [
    "loc_match",
    "loc_pref",
    "loc_views",
    "loc_contacts",
    "anchor_age",
    "anchor_views",
    "anchor_favs",
    "anchor_msgs",
    "anchor_users",
    "user_events",
    "user_messages",
    "user_favs",
    "user_6h",
    "group_size",
    "norm_shared",
    "relative_pop",
    "age_to_anchor",
    "candidate_score",
    "position",
]
NAMES = ITEM + PAIR + CONTEXT
I = len(ITEM)
P = len(PAIR)
NF = len(NAMES)


@njit(cache=True)
def aggregate(item, t, k, user, n):
    a = np.zeros((n, I), np.float32)
    a[:, 10] = 1e7
    last_user = np.full(n, -1, np.int32)
    for r in range(len(item)):
        j = item[r]
        age = -t[r]
        kind = k[r]
        a[j, kind] += 1
        if age <= 3600 and kind == 0:
            a[j, 3] += 1
        if age <= 21600:
            a[j, 4] += 1
        if age <= DAY:
            a[j, 5] += 1
            if kind == 2:
                a[j, 7] += 1
            if kind == 1:
                a[j, 8] += 1
        if age <= 3 * DAY:
            a[j, 6] += 1
        if last_user[j] != user[r]:
            a[j, 9] += 1
            last_user[j] = user[r]
        a[j, 10] = min(a[j, 10], age)
        a[j, 11] = max(a[j, 11], age)
    for j in range(n):
        b = a[j]
        b[12] = (b[2] + 0.3) / (b[9] + 12)
        b[13] = (b[1] + 1) / (b[9] + 12)
        b[14] = (b[5] + 1) / (b[6] + 4)
        b[15] = (
            0.25 * np.log1p(b[9])
            + 0.32 * np.log1p(b[1])
            + 0.65 * np.log1p(b[2])
            + 0.45 * np.log1p(b[5])
            + 0.54 * np.log1p(b[4])
            + 0.42 * np.log1p(b[7])
            + 1.4 * b[12]
            + 0.4 * np.exp(-b[10] / DAY)
        )
    return a


@njit(cache=True)
def touch(j, mark, visited, buf, z):
    if not mark[j]:
        mark[j] = True
        visited[z] = j
        z += 1
        buf[j, 3] = 1e7
        buf[j, 5] = 10000
    return z


@njit(cache=True)
def retrieve(
    item,
    t,
    k,
    user,
    up,
    byitem,
    ip,
    loc,
    g,
    stats,
    hot,
    gp,
    local,
    lp,
    qu,
    qa,
    qt,
    target,
    yp,
):
    # Буфер общий для всех запросов. В конце очищаем только затронутые строки.
    n = len(loc)
    count = len(qa)
    out = np.empty((count * TOP, NF), np.float32)
    ids = np.empty(count * TOP, np.int32)
    labels = np.zeros(count * TOP, np.uint8)
    qp = np.zeros(count + 1, np.int64)
    buf = np.zeros((n, P), np.float32)
    mark = np.zeros(n, np.bool_)
    visited = np.empty(n, np.int32)
    scratch = np.empty(n, np.float32)
    loc_stats = np.zeros((len(lp), 2), np.float32)
    seen_user = np.full(len(up), -1, np.int64)
    seed = np.empty(5, np.int32)
    hit = np.zeros(n, np.bool_)
    offset = 0
    for q in range(count):
        u = qu[q]
        a = qa[q]
        group = g[a]
        aloc = loc[a]
        left = up[u]
        right = up[u + 1]
        z = 0
        seed[0] = a
        ns = 1
        fav = 0
        msg = 0
        recent = 0
        for r in range(right - 1, left - 1, -1):
            j = item[r]
            if j != a and not mark[j] and ns < 5:
                seed[ns] = j
                ns += 1
            z = touch(j, mark, visited, buf, z)
            h = buf[j]
            age = -t[r]
            h[k[r]] += 1
            h[3] = min(h[3], age)
            h[4] = max(h[4], age)
            h[5] = min(h[5], right - r)
            if age <= DAY and k[r] == 0:
                h[6] += 1
            if age <= 21600:
                recent += 1
                if k[r] == 0:
                    h[7] += 1
            if k[r] == 1:
                fav += 1
            if k[r] == 2:
                msg += 1
            loc_stats[loc[j], 0] += 1
            if k[r] == 2:
                loc_stats[loc[j], 1] += 1

        # Опорное объявление и ещё до четырёх недавних интересов покупателя.
        for si in range(ns):
            src = seed[si]
            stamp = 5 * q + si
            used = 0
            limit = 250 if si == 0 else 75
            for b in range(ip[src + 1] - 1, ip[src] - 1, -1):
                center = byitem[b]
                v = user[center]
                if v == u or seen_user[v] == stamp:
                    continue
                seen_user[v] = stamp
                used += 1
                if used > limit:
                    break
                weight = np.exp(t[center] / (14 * DAY))
                for r in range(max(up[v], center - 12), min(up[v + 1], center + 15)):
                    j = item[r]
                    if j == src or j == a:
                        continue
                    delta = t[r] - t[center]
                    if abs(delta) > 2 * DAY:
                        continue
                    z = touch(j, mark, visited, buf, z)
                    h = buf[j]
                    w = weight / (1 + abs(delta) / 3600)
                    if si == 0:
                        h[8] += 1
                        h[9] += w
                        if k[r] == 2:
                            h[10] += 1
                        if k[r] == 1:
                            h[11] += 1
                        if abs(delta) <= 600:
                            h[14] += 1
                        if delta > 0:
                            h[15] += w
                    else:
                        h[12] += w / si
                        if k[r] == 2:
                            h[13] += 1.0 / si

        # Запас на опорное объявление и исключённые контакты.
        for pos in range(gp[group], min(gp[group + 1], gp[group] + TOP + msg + 1)):
            z = touch(hot[pos], mark, visited, buf, z)
        for pos in range(lp[aloc], min(lp[aloc + 1], lp[aloc] + 50)):
            z = touch(local[pos], mark, visited, buf, z)
        valid = 0
        for v in range(z):
            j = visited[v]
            h = buf[j]
            if j == a or h[2] > 0 or g[j] != group:
                continue
            b = stats[j]
            strength = loc_stats[loc[j], 0] / max(1, right - left)
            collaborative = (
                1.1 * h[9]
                + 0.28 * h[8]
                + 1.6 * h[10]
                + 0.7 * h[11]
                + 0.8 * h[12]
                + 1.1 * h[13]
            )
            score = (
                0.51 * b[15]
                + 0.84 * (loc[j] == aloc)
                + 1.4 * strength
                + (2.3 + 2.0 * np.log1p(h[0]) + 4.0 * (h[1] > 0))
                * np.exp(-h[3] / (5 * DAY))
                + 1.35 * np.log1p(collaborative)
                + 1.2 * collaborative / (20 + b[9])
            )
            scratch[valid] = -score
            visited[valid] = j
            valid += 1

        for j in range(yp[q], yp[q + 1]):
            hit[target[j]] = True
        chosen = np.argsort(scratch[:valid])
        for pos in range(min(TOP, valid)):
            idx = chosen[pos]
            j = visited[idx]
            b = stats[j]
            h = buf[j]
            row = out[offset]
            row[:I] = b
            row[I : I + P] = h
            f = row[I + P :]
            f[0] = loc[j] == aloc
            f[1] = loc_stats[loc[j], 0] / max(1, right - left)
            f[2] = loc_stats[loc[j], 0]
            f[3] = loc_stats[loc[j], 1]
            f[4] = -qt[q]
            f[5] = stats[a, 0]
            f[6] = stats[a, 1]
            f[7] = stats[a, 2]
            f[8] = stats[a, 9]
            f[9] = right - left
            f[10] = msg
            f[11] = fav
            f[12] = recent
            f[13] = gp[group + 1] - gp[group]
            f[14] = h[8] / np.sqrt((b[9] + 1) * (stats[a, 9] + 1))
            f[15] = b[15] - stats[a, 15]
            f[16] = h[3] + qt[q]
            f[17] = -scratch[idx]
            f[18] = pos + 1
            ids[offset] = j
            labels[offset] = hit[j]
            offset += 1
        qp[q + 1] = offset
        for j in range(yp[q], yp[q + 1]):
            hit[target[j]] = False
        for r in range(left, right):
            j = item[r]
            loc_stats[loc[j], :] = 0
            buf[j, :] = 0
            mark[j] = False
        for v in range(valid):
            j = visited[v]
            buf[j, :] = 0
            mark[j] = False
        mark[a] = False
        buf[a, :] = 0
    return out[:offset], ids[:offset], labels[:offset], qp
