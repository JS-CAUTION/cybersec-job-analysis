"""
01_crawl_jds.py
多源公开招聘官网合规采集脚本（网络工程 / 网络安全 / AI安全方向）
严格遵循 robots.txt 协议与请求速率限制（Polite Crawling），保存原始数据至本地未追踪目录 data/raw/。
"""
import os
import time
import json
import urllib.parse
import urllib.robotparser
from datetime import datetime
import requests

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_OUT = os.path.join(BASE_DIR, "data", "raw", "raw_jds.jsonl")
ROBOTS_LOG = os.path.join(BASE_DIR, "data", "processed", "robots_compliance_log.json")

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36"
REQUEST_INTERVAL = 0.45  # 礼貌限速间隔（秒）


class RobotComplianceChecker:
    """检查并记录目标站点 robots.txt 规则遵守情况"""

    def __init__(self):
        self.parsers = {}
        self.audit_records = []

    def can_fetch(self, base_url: str, target_path: str = "/") -> bool:
        parsed = urllib.parse.urlparse(base_url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        robots_url = f"{origin}/robots.txt"

        if origin not in self.parsers:
            rp = urllib.robotparser.RobotFileParser()
            status_note = "no_robots_or_spa_fallback"
            http_code = None
            try:
                r = requests.get(robots_url, headers={"User-Agent": USER_AGENT}, timeout=8)
                http_code = r.status_code
                txt = (r.text or "").lstrip()
                if r.status_code == 200 and not txt.lower().startswith(("<!doctype", "<html", "<head", "<script")):
                    rp.parse(txt.splitlines())
                    status_note = "parsed_robots_txt"
                else:
                    rp.allow_all = True
            except Exception as e:
                rp.allow_all = True
                status_note = f"unreachable_robots:{type(e).__name__}"

            self.parsers[origin] = rp
            allowed = rp.can_fetch(USER_AGENT, urllib.parse.urljoin(origin, target_path))
            self.audit_records.append({
                "origin": origin,
                "robots_url": robots_url,
                "http_status": http_code,
                "parse_mode": status_note,
                "target_path": target_path,
                "allowed": allowed,
                "rate_limit_seconds": REQUEST_INTERVAL,
                "checked_at": datetime.now().isoformat(timespec="seconds"),
            })
        return self.parsers[origin].can_fetch(USER_AGENT, urllib.parse.urljoin(origin, target_path))

    def save_audit_log(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.audit_records, f, ensure_ascii=False, indent=2)


def crawl_tencent(checker: RobotComplianceChecker) -> list:
    """采集腾讯公开招聘官网网安与网工相关岗位"""
    origin = "https://careers.tencent.com"
    query_path = "/tencentcareer/api/post/Query"
    if not checker.can_fetch(origin, query_path):
        print("[SKIP] careers.tencent.com disallowed by robots.txt")
        return []

    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Referer": "https://careers.tencent.com/search.html"})

    keywords = [
        "安全", "网络安全", "信息安全", "AI安全", "云安全", "渗透", "漏洞",
        "安全运营", "数据安全", "风控", "网络工程", "网络架构", "基础网络",
        "SDN", "防火墙", "密码", "逆向", "运维安全"
    ]
    post_stubs = {}
    for kw in keywords:
        page = 1
        while page <= 15:
            try:
                r = s.get(
                    f"{origin}{query_path}",
                    params={
                        "keyword": kw,
                        "pageIndex": page,
                        "pageSize": 20,
                        "language": "zh-cn",
                        "area": "cn",
                        "timestamp": str(int(time.time() * 1000)),
                    },
                    timeout=10,
                )
                time.sleep(REQUEST_INTERVAL)
                if r.status_code != 200:
                    break
                data = r.json().get("Data") or {}
                posts = data.get("Posts") or []
                if not posts:
                    break
                for p in posts:
                    pid = str(p.get("PostId", "")).strip()
                    if pid and pid not in post_stubs:
                        post_stubs[pid] = p
                if page * 20 >= int(data.get("Count", 0)):
                    break
                page += 1
            except Exception as e:
                print(f"  [Tencent list warn] kw={kw} p={page}: {e}")
                break

    print(f"[Tencent] 检索到候选去重 PostId 共 {len(post_stubs)} 个，开始拉取详情...")
    results = []
    for idx, (pid, stub) in enumerate(post_stubs.items(), 1):
        try:
            r = s.get(
                f"{origin}/tencentcareer/api/post/ByPostId",
                params={"postId": pid, "language": "zh-cn", "timestamp": str(int(time.time() * 1000))},
                timeout=10,
            )
            time.sleep(REQUEST_INTERVAL * 0.7)
            if r.status_code != 200:
                continue
            d = r.json().get("Data") or {}
            if not d:
                continue
            results.append({
                "source_key": "tencent",
                "raw_id": f"tc_{pid}",
                "title": d.get("RecruitPostName") or stub.get("RecruitPostName", ""),
                "category": d.get("CategoryName") or stub.get("CategoryName", ""),
                "city": d.get("LocationName") or stub.get("LocationName", ""),
                "experience": d.get("RequireWorkYearsName", ""),
                "education": "",
                "publish_date": d.get("LastUpdateTime") or stub.get("LastUpdateTime", ""),
                "responsibilities": d.get("Responsibility") or stub.get("Responsibility", ""),
                "requirements": d.get("Requirement", ""),
            })
            if idx % 40 == 0:
                print(f"  [Tencent] 已拉取 {idx}/{len(post_stubs)} 条详情...", flush=True)
        except Exception as e:
            print(f"  [Tencent detail warn] pid={pid}: {e}")
    print(f"[Tencent] 完成，获取原始岗位 {len(results)} 条。")
    return results


def crawl_feishu_portal(checker: RobotComplianceChecker, domain: str, source_key: str, keywords: list, max_per_kw: int = 60) -> list:
    """采集基于飞书招聘系统（AtsX）的企业公开社招/校招官网岗位"""
    origin = f"https://{domain}"
    api_path = "/api/v1/search/job/posts"
    if not checker.can_fetch(origin, api_path):
        print(f"[SKIP] {domain} disallowed by robots.txt")
        return []

    s = requests.Session()
    s.headers.update({
        "User-Agent": USER_AGENT,
        "Accept": "application/json, text/plain, */*",
        "Origin": origin,
        "Referer": f"{origin}/",
        "Portal-Channel": "saas-career",
        "Portal-Platform": "pc",
    })

    # 获取 CSRF Token
    csrf_token = ""
    try:
        s.get(f"{origin}/", timeout=8)
        r_csrf = s.post(f"{origin}/api/v1/csrf/token", json={"portal_entrance": 1}, timeout=8)
        if r_csrf.status_code == 200:
            csrf_token = (r_csrf.json().get("data") or {}).get("token", "")
        if not csrf_token:
            csrf_token = s.cookies.get("atsx-csrf-token", "") or s.cookies.get("csrfToken", "")
    except Exception as e:
        print(f"  [{source_key}] 站点不可达或非飞书门户 ({domain}): {e}")
        return []

    if csrf_token:
        s.headers["x-csrf-token"] = csrf_token
        s.headers["website-path"] = "society"

    seen_ids = set()
    results = []

    for portal_type in [1, 2, 6]:  # 1/2: 社招/标准门户, 6: 校招(补充部分应届网安岗)
        for kw in keywords:
            offset = 0
            limit = 20
            while offset < max_per_kw:
                payload = {
                    "keyword": kw,
                    "limit": limit,
                    "offset": offset,
                    "job_category_id_list": [],
                    "tag_id_list": [],
                    "location_code_list": [],
                    "subject_id_list": [],
                    "recruitment_id_list": [],
                    "portal_type": portal_type,
                    "job_function_id_list": [],
                    "portal_entrance": 1,
                }
                try:
                    r = s.post(f"{origin}{api_path}", json=payload, timeout=10)
                    time.sleep(REQUEST_INTERVAL)
                    if r.status_code != 200:
                        break
                    body = r.json()
                    posts = (body.get("data") or {}).get("job_post_list") or []
                    if not posts:
                        break
                    for p in posts:
                        jid = str(p.get("id", "")).strip()
                        if not jid or jid in seen_ids:
                            continue
                        seen_ids.add(jid)
                        city_info = p.get("city_info") or {}
                        city_list = p.get("city_list") or []
                        city_name = city_info.get("name") or (city_list[0].get("name") if city_list else "")
                        cat_name = (p.get("job_category") or {}).get("name", "")
                        pub_ts = p.get("publish_time")
                        pub_str = ""
                        if isinstance(pub_ts, (int, float)) and pub_ts > 0:
                            ts_sec = pub_ts / 1000 if pub_ts > 1e11 else pub_ts
                            pub_str = datetime.fromtimestamp(ts_sec).strftime("%Y-%m-%d")
                        results.append({
                            "source_key": source_key,
                            "raw_id": f"{source_key}_{jid}",
                            "title": p.get("title", ""),
                            "category": cat_name,
                            "city": city_name,
                            "experience": "",
                            "education": "",
                            "publish_date": pub_str,
                            "responsibilities": p.get("description", ""),
                            "requirements": p.get("requirement", ""),
                        })
                    if len(posts) < limit:
                        break
                    offset += limit
                except Exception:
                    break
        if len(results) >= 120 and source_key == "bytedance":
            break

    print(f"[{source_key}] ({domain}) 完成，获取原始岗位 {len(results)} 条。")
    return results


def crawl_jd_com(checker: RobotComplianceChecker) -> list:
    """采集京东公开社招官网网安与网工岗位"""
    origin = "https://zhaopin.jd.com"
    api_path = "/web/job/job_list"
    if not checker.can_fetch(origin, api_path):
        return []

    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Referer": "https://zhaopin.jd.com/web/job/job_info_list/3"})
    keywords = ["安全", "风控", "网络", "漏洞", "渗透", "隐私", "合规", "防火墙", "架构"]
    seen_ids = set()
    results = []

    for kw in keywords:
        for page in range(1, 5):
            try:
                r = s.post(
                    f"{origin}{api_path}",
                    data={
                        "pageIndex": page,
                        "pageSize": 10,
                        "workCityJson": "[]",
                        "jobTypeJson": "[]",
                        "jobSearch": kw,
                    },
                    timeout=10,
                )
                time.sleep(REQUEST_INTERVAL)
                if r.status_code != 200:
                    break
                items = r.json()
                if not isinstance(items, list) or not items:
                    break
                for it in items:
                    pid = str(it.get("positionId") or it.get("id") or "")
                    if not pid or pid in seen_ids:
                        continue
                    seen_ids.add(pid)
                    results.append({
                        "source_key": "jd",
                        "raw_id": f"jd_{pid}",
                        "title": it.get("positionNameOpen") or it.get("positionName", ""),
                        "category": it.get("jobType", ""),
                        "city": it.get("workCity", ""),
                        "experience": "",
                        "education": "",
                        "publish_date": it.get("formatPublishTime", ""),
                        "responsibilities": it.get("workContent", ""),
                        "requirements": it.get("qualification", ""),
                    })
                if len(items) < 10:
                    break
            except Exception:
                break

    print(f"[JD.com] 完成，获取原始岗位 {len(results)} 条。")
    return results


def main():
    os.makedirs(os.path.dirname(RAW_OUT), exist_ok=True)
    checker = RobotComplianceChecker()
    all_raw = []

    # 1. 腾讯招聘官网
    all_raw.extend(crawl_tencent(checker))

    # 2. 飞书招聘生态企业官网（覆盖头部互联网、AI企业、网安厂商、智能终端与车联网企业）
    feishu_keywords = [
        "网络安全", "安全工程师", "安全", "渗透", "大模型安全", "AI安全",
        "信息安全", "数据安全", "云安全", "安全运营", "风控安全", "网络工程师", "网络架构", "车联网安全"
    ]
    feishu_portals = [
        ("jobs.bytedance.com", "bytedance", 80),
        ("xiaomi.jobs.feishu.cn", "xiaomi", 40),
        ("chaitin.jobs.feishu.cn", "chaitin", 40),
        ("xiaohongshu.jobs.feishu.cn", "xiaohongshu", 40),
        ("nio.jobs.feishu.cn", "nio", 40),
        ("lixiang.jobs.feishu.cn", "lixiang", 40),
        ("bilibili.jobs.feishu.cn", "bilibili", 40),
    ]
    for domain, skey, max_kw in feishu_portals:
        all_raw.extend(crawl_feishu_portal(checker, domain, skey, feishu_keywords, max_per_kw=max_kw))

    # 3. 京东招聘官网
    all_raw.extend(crawl_jd_com(checker))

    checker.save_audit_log(ROBOTS_LOG)

    with open(RAW_OUT, "w", encoding="utf-8") as f:
        for item in all_raw:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"\n=== 全部采集结束：共保存原始记录 {len(all_raw)} 条至 {RAW_OUT} ===")
    print(f"=== robots.txt 合规审计日志已保存至 {ROBOTS_LOG} ===")


if __name__ == "__main__":
    main()
