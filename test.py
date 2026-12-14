targets = [
    "newCloudCodeTransport",
    "stripHTTP2NextProto",
    "isHTTP2NextProto",
    "CreateCloudCodeHTTPClient",
    "ResponseHeaderTimeout",
    "streamIdleTimeout",
    "TLSNextProto",
]

for target in targets:
    matches = [
        f for f in functions
        if target.lower() in f["name"].lower()
    ]

    print(f"\n=== {target}: {len(matches)} ===")

    for f in matches:
        print(
            f"0x{f['entry_off']:08x} "
            f"{f['name']}"
        )