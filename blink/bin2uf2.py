#!/usr/bin/env python3
"""
Convert a raw binary file to UF2 format for RP2040 (or any ARM microcontroller).

Usage: bin2uf2.py <input.bin> <output.uf2> [--base ADDR] [--family FAMILY_ID]
"""

import argparse
import struct
import sys

UF2_MAGIC_START0 = 0x0A324655  # "UF2\n"
UF2_MAGIC_START1 = 0x9E5D5157
UF2_MAGIC_END    = 0x0AB16F30
UF2_FLAG_FAMILYID_PRESENT = 0x00002000
UF2_PAYLOAD_SIZE = 256


def bin_to_uf2(data: bytes, base_addr: int, family_id: int) -> bytes:
    blocks = []
    num_blocks = (len(data) + UF2_PAYLOAD_SIZE - 1) // UF2_PAYLOAD_SIZE

    for i in range(num_blocks):
        chunk = data[i * UF2_PAYLOAD_SIZE:(i + 1) * UF2_PAYLOAD_SIZE]
        chunk = chunk.ljust(UF2_PAYLOAD_SIZE, b'\x00')  # pad last block

        target_addr = base_addr + i * UF2_PAYLOAD_SIZE

        # UF2 block layout (512 bytes total):
        #  32 bytes header + 476 bytes data area (only 256 used) + 4 bytes magic end
        header = struct.pack(
            '<IIIIIIII',
            UF2_MAGIC_START0,
            UF2_MAGIC_START1,
            UF2_FLAG_FAMILYID_PRESENT,
            target_addr,
            UF2_PAYLOAD_SIZE,
            i,
            num_blocks,
            family_id,
        )
        # 32 header + 256 payload + 220 padding + 4 magic end = 512
        padding = b'\x00' * (512 - 32 - UF2_PAYLOAD_SIZE - 4)
        footer = struct.pack('<I', UF2_MAGIC_END)

        blocks.append(header + chunk + padding + footer)

    return b''.join(blocks)


def main():
    parser = argparse.ArgumentParser(description='Convert binary to UF2')
    parser.add_argument('input',  help='Input .bin file')
    parser.add_argument('output', help='Output .uf2 file')
    parser.add_argument('--base',   default='0x10000000',
                        help='Flash base address (default: 0x10000000)')
    parser.add_argument('--family', default='0xe48bff56',
                        help='UF2 family ID (default: 0xe48bff56 for RP2040)')
    args = parser.parse_args()

    base_addr = int(args.base, 0)
    family_id = int(args.family, 0)

    with open(args.input, 'rb') as f:
        data = f.read()

    uf2_data = bin_to_uf2(data, base_addr, family_id)

    with open(args.output, 'wb') as f:
        f.write(uf2_data)

    print(f'Wrote {len(uf2_data) // 512} UF2 blocks to {args.output}')
    print(f'  base address : 0x{base_addr:08X}')
    print(f'  family ID    : 0x{family_id:08X}')
    print(f'  binary size  : {len(data)} bytes')


if __name__ == '__main__':
    main()
