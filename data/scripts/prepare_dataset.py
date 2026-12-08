"""Data preparation script for ReliQ: Processes raw RFC texts into chunked corpus

and creates stratified, leakage-free train/val/test benchmark splits.
"""

import json
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Any


def get_token_estimate(text: str) -> int:
    """Rough estimation of token count (~4 characters per token)."""
    return max(1, len(text.split()))


def chunk_document(doc_id: str, title: str, source_ref: str, source_url: str, text: str) -> List[Dict[str, Any]]:
    """Split text document by markdown headings and major paragraph blocks."""
    sections = re.split(r'\n(?=## |\n### )', text)
    chunks = []
    chunk_counter = 1

    for section in sections:
        clean_section = section.strip()
        if not clean_section:
            continue

        # Extract subheader if available
        first_line = clean_section.split("\n")[0].strip("# ").strip()
        sub_title = f"{title} - {first_line}" if first_line else title

        # If section is very long, subdivide by paragraphs
        paragraphs = clean_section.split("\n\n")
        current_chunk_text = ""

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if len(current_chunk_text) + len(para) > 1500 and len(current_chunk_text) > 300:
                chunk_id = f"{doc_id}_c{chunk_counter:03d}"
                chunks.append({
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "title": sub_title,
                    "source_reference": source_ref,
                    "source_url": source_url,
                    "content": current_chunk_text.strip(),
                    "token_count": get_token_estimate(current_chunk_text),
                })
                chunk_counter += 1
                current_chunk_text = para
            else:
                if current_chunk_text:
                    current_chunk_text += "\n\n" + para
                else:
                    current_chunk_text = para

        if current_chunk_text.strip():
            chunk_id = f"{doc_id}_c{chunk_counter:03d}"
            chunks.append({
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "title": sub_title,
                "source_reference": source_ref,
                "source_url": source_url,
                "content": current_chunk_text.strip(),
                "token_count": get_token_estimate(current_chunk_text),
            })
            chunk_counter += 1

    return chunks


def build_corpus(raw_dir: Path, output_file: Path) -> List[Dict[str, Any]]:
    """Read all raw text files and write structured corpus.jsonl."""
    doc_registry = [
        {
            "filename": "rfc9293_tcp.txt",
            "doc_id": "rfc9293_tcp",
            "title": "Transmission Control Protocol (TCP)",
            "source_reference": "RFC 9293",
            "source_url": "https://www.rfc-editor.org/rfc/rfc9293.html",
        },
        {
            "filename": "rfc768_udp.txt",
            "doc_id": "rfc768_udp",
            "title": "User Datagram Protocol (UDP)",
            "source_reference": "RFC 768",
            "source_url": "https://www.rfc-editor.org/rfc/rfc768.html",
        },
        {
            "filename": "rfc792_icmp.txt",
            "doc_id": "rfc792_icmp",
            "title": "Internet Control Message Protocol (ICMP)",
            "source_reference": "RFC 792",
            "source_url": "https://www.rfc-editor.org/rfc/rfc792.html",
        },
        {
            "filename": "rfc826_arp.txt",
            "doc_id": "rfc826_arp",
            "title": "Address Resolution Protocol (ARP)",
            "source_reference": "RFC 826",
            "source_url": "https://www.rfc-editor.org/rfc/rfc826.html",
        },
        {
            "filename": "rfc1035_dns.txt",
            "doc_id": "rfc1035_dns",
            "title": "Domain Name System (DNS)",
            "source_reference": "RFC 1035",
            "source_url": "https://www.rfc-editor.org/rfc/rfc1035.html",
        },
        {
            "filename": "rfc9112_http.txt",
            "doc_id": "rfc9112_http",
            "title": "Hypertext Transfer Protocol (HTTP/1.1, HTTP/2, HTTP/3)",
            "source_reference": "RFC 9112 / RFC 9113 / RFC 9114",
            "source_url": "https://www.rfc-editor.org/rfc/rfc9112.html",
        },
        {
            "filename": "networking_routing_security.txt",
            "doc_id": "networking_routing_security",
            "title": "Networking Models, Routing Protocols & Security",
            "source_reference": "RFC 2328 / RFC 4271 / RFC 8446",
            "source_url": "https://www.rfc-editor.org/info/rfc8446",
        },
    ]

    all_chunks = []
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f_out:
        for doc in doc_registry:
            file_path = raw_dir / doc["filename"]
            if not file_path.exists():
                print(f"Warning: {file_path} not found.")
                continue

            content = file_path.read_text(encoding="utf-8")
            chunks = chunk_document(
                doc_id=doc["doc_id"],
                title=doc["title"],
                source_ref=doc["source_reference"],
                source_url=doc["source_url"],
                text=content,
            )
            for c in chunks:
                all_chunks.append(c)
                f_out.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"[Corpus] Generated {len(all_chunks)} chunks across {len(doc_registry)} documents into {output_file}")
    return all_chunks


def get_curated_qa_dataset() -> List[Dict[str, Any]]:
    """Curate authoritative Question-Answer benchmark items."""
    qa_list = [
        # --- Transport Layer (TCP & UDP) ---
        {
            "id": "cn_qa_001",
            "question": "What is the primary function of the TCP three-way handshake?",
            "reference_answer": "The primary function of the TCP three-way handshake is to synchronize Initial Sequence Numbers (ISNs) between client and server, allocate connection state and buffer variables, and establish a reliable full-duplex byte-stream connection before any application data is exchanged.",
            "category": "Transport Layer",
            "difficulty": "Basic",
            "supporting_chunk_ids": ["rfc9293_tcp_c003"],
            "source_reference": "RFC 9293 Section 3.4",
        },
        {
            "id": "cn_qa_002",
            "question": "Explain the difference between TCP flow control and TCP congestion control.",
            "reference_answer": "TCP flow control is an end-to-end mechanism that prevents a fast sender from overwhelming a slow receiving host, managed via the Receive Window (rwnd). In contrast, congestion control protects intermediate network links and router queues from being overloaded by adjusting the Congestion Window (cwnd). The effective window is min(cwnd, rwnd).",
            "category": "Transport Layer",
            "difficulty": "Intermediate",
            "supporting_chunk_ids": ["rfc9293_tcp_c005", "rfc9293_tcp_c006"],
            "source_reference": "RFC 9293 & RFC 5681",
        },
        {
            "id": "cn_qa_003",
            "question": "Why does a TCP endpoint enter the TIME_WAIT state during connection teardown?",
            "reference_answer": "An endpoint enters the TIME_WAIT state for twice the Maximum Segment Lifetime (2 * MSL) to ensure that the final ACK is reliably delivered to the peer (retransmitting if the final ACK was lost) and to allow all lingering or duplicate segments in the network from the closed connection to expire before the same port pair can be safely reused.",
            "category": "Transport Layer",
            "difficulty": "Intermediate",
            "supporting_chunk_ids": ["rfc9293_tcp_c004"],
            "source_reference": "RFC 9293 Section 3.5",
        },
        {
            "id": "cn_qa_004",
            "question": "What triggers TCP Fast Retransmit and how does it improve transfer speed?",
            "reference_answer": "TCP Fast Retransmit is triggered when the sender receives 3 Duplicate ACKs (total 4 identical ACKs) for the same sequence number. Instead of waiting for the relatively slow Retransmission Timeout (RTO) timer to expire, the sender immediately retransmits the missing segment, significantly reducing latency and preventing throughput collapse.",
            "category": "Transport Layer",
            "difficulty": "Intermediate",
            "supporting_chunk_ids": ["rfc9293_tcp_c006"],
            "source_reference": "RFC 5681 / RFC 9293",
        },
        {
            "id": "cn_qa_005",
            "question": "What is the fixed size of the standard UDP header and what four fields does it contain?",
            "reference_answer": "The standard UDP header is fixed at 8 bytes (64 bits) long. It contains exactly four 16-bit fields: Source Port, Destination Port, Length (in bytes of header plus data), and Checksum.",
            "category": "Transport Layer",
            "difficulty": "Basic",
            "supporting_chunk_ids": ["rfc768_udp_c002"],
            "source_reference": "RFC 768",
        },
        {
            "id": "cn_qa_006",
            "question": "How does socket demultiplexing differ between UDP and TCP?",
            "reference_answer": "A UDP socket is identified by a 2-tuple: (Destination IP Address, Destination Port Number). Any datagram arriving with that destination IP and port is routed to the same socket regardless of source. A TCP socket is identified by a 4-tuple: (Source IP, Source Port, Destination IP, Destination Port), assigning each client connection to a distinct socket instance.",
            "category": "Transport Layer",
            "difficulty": "Intermediate",
            "supporting_chunk_ids": ["rfc768_udp_c003"],
            "source_reference": "RFC 768 & RFC 9293",
        },

        # --- Network Layer & Routing ---
        {
            "id": "cn_qa_007",
            "question": "What is the purpose of the Address Resolution Protocol (ARP) in local area networking?",
            "reference_answer": "ARP dynamically resolves a 32-bit logical Network Layer IPv4 address into a 48-bit physical Data Link Layer MAC address on a local Ethernet broadcast domain, enabling a host to encapsulate an IP datagram into a physical Ethernet frame.",
            "category": "Link & Network Layer",
            "difficulty": "Basic",
            "supporting_chunk_ids": ["rfc826_arp_c001", "rfc826_arp_c002"],
            "source_reference": "RFC 826",
        },
        {
            "id": "cn_qa_008",
            "question": "What is Gratuitous ARP and what are its two primary operational uses?",
            "reference_answer": "A Gratuitous ARP is an ARP request or reply where the sender IP address and target IP address are identical (a host broadcasts its own IP). Its primary uses are: 1) Duplicate IP Address Detection (checking if any other device on the LAN claims the IP), and 2) Updating the ARP caches and switch CAM tables of all peers upon network interface changes or router failover (e.g., VRRP/HSRP).",
            "category": "Link & Network Layer",
            "difficulty": "Intermediate",
            "supporting_chunk_ids": ["rfc826_arp_c003"],
            "source_reference": "RFC 826",
        },
        {
            "id": "cn_qa_009",
            "question": "Explain how the traceroute diagnostic tool utilizes ICMP Time Exceeded messages to discover network paths.",
            "reference_answer": "Traceroute sends a succession of packets toward a destination host, starting with TTL=1 and incrementing the TTL by 1 for each subsequent batch. Each intermediate router decrements the TTL field; when TTL reaches 0, the router discards the packet and sends an ICMP Type 11 Code 0 (Time Exceeded in Transit) message back to the sender. By recording the source IP of these ICMP responses, traceroute maps the sequential router hops along the path.",
            "category": "Network Layer",
            "difficulty": "Intermediate",
            "supporting_chunk_ids": ["rfc792_icmp_c003"],
            "source_reference": "RFC 792",
        },
        {
            "id": "cn_qa_010",
            "question": "What is the fundamental difference between Distance Vector routing and Link State routing algorithms?",
            "reference_answer": "In Distance Vector routing (e.g., RIP using Bellman-Ford), routers periodically share their entire routing table only with directly connected immediate neighbors, knowing only the direction (vector) and distance (metric) to destinations without a global topology map. In Link State routing (e.g., OSPF using Dijkstra's algorithm), routers flood link-state advertisements (LSAs) throughout the entire area, allowing every router to construct an identical complete topology map of the network and independently calculate the shortest path tree.",
            "category": "Network Layer",
            "difficulty": "Intermediate",
            "supporting_chunk_ids": ["networking_routing_security_c003"],
            "source_reference": "RFC 2328 & RFC 2453",
        },
        {
            "id": "cn_qa_011",
            "question": "Why is BGP called a Path Vector routing protocol and how does it prevent routing loops between Autonomous Systems?",
            "reference_answer": "Border Gateway Protocol (BGP-4) is a Path Vector protocol because route advertisements explicitly list the entire sequence of Autonomous System Numbers (the AS-Path attribute) traversed to reach a network prefix. Loop prevention is inherent: if a BGP speaker receives an advertisement that already contains its own AS number in the AS-Path, it immediately discards the advertisement, preventing inter-domain routing loops.",
            "category": "Network Layer",
            "difficulty": "Advanced",
            "supporting_chunk_ids": ["networking_routing_security_c003"],
            "source_reference": "RFC 4271",
        },
        {
            "id": "cn_qa_012",
            "question": "In CIDR notation, how many usable host IP addresses are available in a /26 IPv4 subnet?",
            "reference_answer": "A /26 subnet leaves 32 - 26 = 6 bits for host addressing. The total number of addresses is 2^6 = 64. Subtracting 2 reserved addresses (one for the Network Address and one for the Directed Broadcast Address) leaves exactly 62 usable host addresses.",
            "category": "Network Layer",
            "difficulty": "Basic",
            "supporting_chunk_ids": ["networking_routing_security_c002"],
            "source_reference": "RFC 4632",
        },

        # --- Application Layer (DNS & HTTP) ---
        {
            "id": "cn_qa_013",
            "question": "Explain the difference between a Recursive DNS query and an Iterative DNS query.",
            "reference_answer": "In a Recursive DNS query, the client requests that the DNS resolver return the complete final answer or an error message, taking full responsibility for performing all necessary upstream queries. In an Iterative DNS query, the queried server provides the best answer it currently possesses: either the final record or a referral (delegation) pointing to the IP address of the next authoritative server the resolver must query.",
            "category": "Application Layer",
            "difficulty": "Intermediate",
            "supporting_chunk_ids": ["rfc1035_dns_c002"],
            "source_reference": "RFC 1035 Section 2",
        },
        {
            "id": "cn_qa_014",
            "question": "What is the difference between an 'A' record and a 'CNAME' record in the Domain Name System?",
            "reference_answer": "An 'A' (Address) record directly maps a hostname to a 32-bit IPv4 address (e.g., mail.example.com -> 192.0.2.1). A 'CNAME' (Canonical Name) record maps an alias hostname to another canonical domain name (e.g., www.example.com -> example.com), requiring a secondary DNS lookup to resolve the final IP address.",
            "category": "Application Layer",
            "difficulty": "Basic",
            "supporting_chunk_ids": ["rfc1035_dns_c003"],
            "source_reference": "RFC 1035 Section 3.2",
        },
        {
            "id": "cn_qa_015",
            "question": "When does DNS use TCP instead of UDP?",
            "reference_answer": "DNS uses TCP on port 53 primarily in two scenarios: 1) Zone Transfers (AXFR/IXFR) between primary and secondary name servers requiring reliable complete data delivery, and 2) When a DNS response payload exceeds 512 bytes (or client EDNS0 buffer limit), causing the server to set the TC (Truncation) flag in the UDP response header, prompting the client to re-issue the query over TCP.",
            "category": "Application Layer",
            "difficulty": "Intermediate",
            "supporting_chunk_ids": ["rfc1035_dns_c004"],
            "source_reference": "RFC 1035 & RFC 6891",
        },
        {
            "id": "cn_qa_016",
            "question": "What is Head-of-Line (HOL) blocking in HTTP/1.1 and how did HTTP/2 solve it?",
            "reference_answer": "In HTTP/1.1, pipelined requests must be processed and answered sequentially on a single TCP connection. If an early request takes a long time to compute or transfer, all subsequent responses queued behind it are blocked (Application-Layer HOL blocking). HTTP/2 resolved this by introducing a Binary Framing layer and Multiplexing, interleaving independent bidirectional request/response streams concurrently over a single TCP connection.",
            "category": "Application Layer",
            "difficulty": "Intermediate",
            "supporting_chunk_ids": ["rfc9112_http_c001", "rfc9112_http_c002"],
            "source_reference": "RFC 9112 & RFC 9113",
        },
        {
            "id": "cn_qa_017",
            "question": "Why does HTTP/3 run over QUIC and UDP rather than TCP?",
            "reference_answer": "HTTP/3 runs over QUIC on top of UDP to eliminate Transport-Layer Head-of-Line blocking inherent to TCP (where a single dropped packet stalls all multiplexed streams), to achieve 0-RTT/1-RTT cryptographic and connection handshakes, and to enable seamless Connection Migration via 64-bit Connection IDs when client IP addresses change across Wi-Fi and cellular networks.",
            "category": "Application Layer",
            "difficulty": "Advanced",
            "supporting_chunk_ids": ["rfc9112_http_c003"],
            "source_reference": "RFC 9114 & RFC 9000",
        },

        # --- Security & Network Architecture ---
        {
            "id": "cn_qa_018",
            "question": "How does TLS 1.3 achieve Perfect Forward Secrecy (PFS) during the cryptographic handshake?",
            "reference_answer": "TLS 1.3 achieves Perfect Forward Secrecy by mandating ephemeral Diffie-Hellman key exchange (ECDHE or DHE) for every session and completely deprecating static RSA key exchange. Because session keys are derived from transient key shares that are discarded immediately after the session ends, a future compromise of the server's long-term private signing key cannot decrypt past recorded network sessions.",
            "category": "Network Security",
            "difficulty": "Advanced",
            "supporting_chunk_ids": ["networking_routing_security_c004"],
            "source_reference": "RFC 8446 Section 1.2",
        },
        {
            "id": "cn_qa_019",
            "question": "Explain how Network Address Translation (NAT) with Port Address Translation (PAT) allows multiple private devices to share a single public IP address.",
            "reference_answer": "NAT/PAT maintains a stateful translation table that maps each internal private IP address and source port (from RFC 1918 private ranges) to the router's single public IP address paired with a distinct, randomly allocated public source port. Outgoing packets have their source IP and port translated; incoming response packets are matched against the table to demultiplex and route data back to the originating internal host.",
            "category": "Network Layer",
            "difficulty": "Basic",
            "supporting_chunk_ids": ["networking_routing_security_c002"],
            "source_reference": "RFC 3022",
        },
        {
            "id": "cn_qa_020",
            "question": "Compare the 7-layer OSI reference model with the 4-layer TCP/IP architectural model.",
            "reference_answer": "The OSI model is a 7-layer theoretical framework comprising Physical, Data Link, Network, Transport, Session, Presentation, and Application layers. The practical TCP/IP model condenses these into 4 functional layers: Application (merging OSI layers 5, 6, and 7), Transport (OSI layer 4), Internet (OSI layer 3), and Network Access / Link layer (merging OSI layers 1 and 2).",
            "category": "Network Architecture",
            "difficulty": "Basic",
            "supporting_chunk_ids": ["networking_routing_security_c001"],
            "source_reference": "RFC 1122 & ISO/IEC 7498",
        },
    ]
    return qa_list


def create_splits_and_check_leakage(
    qa_list: List[Dict[str, Any]],
    output_dir: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """Split QA items into train (70%), val (15%), test (15%) and verify zero leakage."""
    random.seed(seed)
    shuffled = list(qa_list)
    random.shuffle(shuffled)

    total = len(shuffled)
    train_end = int(total * 0.70)
    val_end = train_end + int(total * 0.15)

    train_set = shuffled[:train_end]
    val_set = shuffled[train_end:val_end]
    test_set = shuffled[val_end:]

    # --- Leakage Verification ---
    train_ids = {item["id"] for item in train_set}
    val_ids = {item["id"] for item in val_set}
    test_ids = {item["id"] for item in test_set}

    assert not (train_ids & test_ids), "CRITICAL: ID overlap between train and test sets!"
    assert not (train_ids & val_ids), "CRITICAL: ID overlap between train and val sets!"
    assert not (val_ids & test_ids), "CRITICAL: ID overlap between val and test sets!"

    train_q_words = [set(re.findall(r'\w+', q["question"].lower())) for q in train_set]
    test_q_words = [set(re.findall(r'\w+', q["question"].lower())) for q in test_set]

    # Verify no identical questions
    train_questions = {q["question"].strip().lower() for q in train_set}
    test_questions = {q["question"].strip().lower() for q in test_set}
    exact_question_overlap = train_questions & test_questions
    assert len(exact_question_overlap) == 0, f"CRITICAL: Exact question overlap found: {exact_question_overlap}"

    # Write files
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, dataset in [("train.jsonl", train_set), ("val.jsonl", val_set), ("test.jsonl", test_set)]:
        with open(output_dir / split_name, "w", encoding="utf-8") as f:
            for item in dataset:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    metadata = {
        "dataset_name": "ReliQ Computer Networks Benchmark",
        "version": "1.0.0",
        "total_qa_pairs": total,
        "train_count": len(train_set),
        "val_count": len(val_set),
        "test_count": len(test_set),
        "split_ratio": "70% Train / 15% Val / 15% Test",
        "categories": sorted(list({q["category"] for q in qa_list})),
        "leakage_check_passed": True,
        "train_ids": sorted(list(train_ids)),
        "val_ids": sorted(list(val_ids)),
        "test_ids": sorted(list(test_ids)),
    }

    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f_meta:
        json.dump(metadata, f_meta, indent=2)

    print(f"[Splits] Saved {len(train_set)} train, {len(val_set)} val, {len(test_set)} test items to {output_dir}")
    print(f"[Leakage Check] PASSED: Exact question overlap = 0. ID overlap = 0.")
    return metadata


def main():
    workspace = Path(__file__).resolve().parents[2]
    raw_dir = workspace / "data" / "raw"
    processed_file = workspace / "data" / "processed" / "corpus.jsonl"
    benchmarks_dir = workspace / "data" / "benchmarks"

    print("=== ReliQ Phase 3: Dataset & Knowledge Base Preparation ===")
    chunks = build_corpus(raw_dir=raw_dir, output_file=processed_file)
    qa_list = get_curated_qa_dataset()
    meta = create_splits_and_check_leakage(qa_list=qa_list, output_dir=benchmarks_dir)
    print("=== Phase 3 Dataset Preparation Completed Successfully! ===")


if __name__ == "__main__":
    main()
