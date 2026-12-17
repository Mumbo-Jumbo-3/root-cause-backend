"""Solana treasury: sign SPL USDC transfers, reconcile them and watch reserves.

USDC has six decimals, so one base unit is one micro-USD. A transfer's signed
bytes and signature are stored before broadcast. After that, only the chain
decides: a payout is confirmed once finalized, and refunded only when the
transaction failed on chain or its blockhash expired unseen.
"""

import base64
import logging
from dataclasses import dataclass

import httpx
from solders.hash import Hash
from solders.instruction import AccountMeta, Instruction
from solders.keypair import Keypair
from solders.message import Message
from solders.pubkey import Pubkey
from solders.transaction import Transaction

from health_agent.config import Settings, get_settings

logger = logging.getLogger(__name__)

TOKEN_PROGRAM = Pubkey.from_string("TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA")
ATA_PROGRAM = Pubkey.from_string("ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL")
SYSTEM_PROGRAM = Pubkey.from_string("11111111111111111111111111111111")
COMPUTE_BUDGET_PROGRAM = Pubkey.from_string("ComputeBudget111111111111111111111111111111")
MEMO_PROGRAM = Pubkey.from_string("MemoSq4gqABAXKb96qnH8TysNcWxMyWCqXgDLGmfcHr")
USDC_DECIMALS = 6
INVALID_PARAMS = -32602  # what getTokenAccountBalance answers for a missing account


class RpcError(Exception):
    """The node answered with a JSON-RPC error."""


class SolanaRpc:
    """JSON-RPC boundary. Tests replace `rpc()` with a fake."""

    def __init__(self, url: str):
        self.url = url

    def call(self, method: str, params: list):
        response = httpx.post(self.url, json={"jsonrpc": "2.0", "id": 1, "method": method,
                                              "params": params}, timeout=15)
        response.raise_for_status()
        body = response.json()
        if body.get("error"):
            raise RpcError(body["error"])
        return body["result"]

    def latest_blockhash(self) -> tuple[str, int]:
        value = self.call("getLatestBlockhash", [{"commitment": "confirmed"}])["value"]
        return value["blockhash"], value["lastValidBlockHeight"]

    def block_height(self) -> int:
        """Finalized, so a height past a blockhash's last valid one is final."""
        return self.call("getBlockHeight", [{"commitment": "finalized"}])

    def send(self, transaction_b64: str) -> str:
        return self.call("sendTransaction", [transaction_b64, {
            "encoding": "base64", "preflightCommitment": "confirmed", "maxRetries": 5}])

    def status(self, signature: str) -> dict | None:
        result = self.call("getSignatureStatuses", [[signature], {"searchTransactionHistory": True}])
        return result["value"][0]

    def account(self, address: Pubkey) -> dict | None:
        return self.call("getAccountInfo", [str(address), {"encoding": "base64",
                                                          "commitment": "confirmed"}])["value"]

    def token_balance(self, account: Pubkey) -> int:
        try:
            result = self.call("getTokenAccountBalance", [str(account), {"commitment": "confirmed"}])
        except RpcError as exc:
            if (exc.args[0] or {}).get("code") != INVALID_PARAMS:
                raise  # an unhealthy node is not an empty treasury
            return 0  # no token account yet
        return int(result["value"]["amount"])

    def lamports(self, account: Pubkey) -> int:
        return self.call("getBalance", [str(account), {"commitment": "confirmed"}])["value"]


def rpc() -> SolanaRpc:
    return SolanaRpc(get_settings().solana_rpc_url)


def configured(settings: Settings) -> bool:
    return bool(settings.solana_treasury_secret)


def treasury(settings: Settings) -> Keypair:
    return Keypair.from_base58_string(settings.solana_treasury_secret)


def associated_token_address(owner: Pubkey, mint: Pubkey) -> Pubkey:
    return Pubkey.find_program_address([bytes(owner), bytes(TOKEN_PROGRAM), bytes(mint)], ATA_PROGRAM)[0]


def wallet_address(address: str) -> Pubkey | None:
    """A wallet that can own a USDC account. Off-curve addresses (PDAs and token
    accounts) are refused, so a pasted token account is never used as an owner."""
    try:
        key = Pubkey.from_string(address)
    except ValueError:
        return None
    return key if str(key) == address and key.is_on_curve() else None


def receivable(client: SolanaRpc, settings: Settings, destination: Pubkey) -> bool:
    """Whether USDC sent here stays spendable by its owner: not the treasury itself,
    and on chain either unused or a plain system-owned wallet. This refuses programs,
    sysvars, mints and token accounts, whose USDC account nobody could sign for."""
    if destination == treasury(settings).pubkey():
        return False
    info = client.account(destination)
    return info is None or (info["owner"] == str(SYSTEM_PROGRAM) and not info["executable"])


@dataclass(frozen=True)
class SignedTransfer:
    signature: str
    transaction_b64: str
    last_valid_block_height: int


def sign_transfer(settings: Settings, destination: Pubkey, amount_micro_usd: int,
                  blockhash: str, last_valid_block_height: int, memo: str) -> SignedTransfer:
    """`memo` names the payout. It also keeps two equal transfers in one blockhash
    window distinct, which the network would otherwise treat as one."""
    payer = treasury(settings)
    mint = Pubkey.from_string(settings.usdc_mint)
    source = associated_token_address(payer.pubkey(), mint)
    target = associated_token_address(destination, mint)
    instructions = []
    if settings.solana_priority_micro_lamports:
        instructions.append(Instruction(
            COMPUTE_BUDGET_PROGRAM,
            bytes([3]) + settings.solana_priority_micro_lamports.to_bytes(8, "little"), []))
    # The treasury pays rent for the destination's USDC account when it is missing.
    instructions.append(Instruction(ATA_PROGRAM, bytes([1]), [
        AccountMeta(payer.pubkey(), True, True),
        AccountMeta(target, False, True),
        AccountMeta(destination, False, False),
        AccountMeta(mint, False, False),
        AccountMeta(SYSTEM_PROGRAM, False, False),
        AccountMeta(TOKEN_PROGRAM, False, False),
    ]))
    instructions.append(Instruction(  # TransferChecked
        TOKEN_PROGRAM,
        bytes([12]) + amount_micro_usd.to_bytes(8, "little") + bytes([USDC_DECIMALS]),
        [
            AccountMeta(source, False, True),
            AccountMeta(mint, False, False),
            AccountMeta(target, False, True),
            AccountMeta(payer.pubkey(), True, False),
        ],
    ))
    instructions.append(Instruction(MEMO_PROGRAM, memo.encode(), []))
    recent = Hash.from_string(blockhash)
    transaction = Transaction([payer], Message.new_with_blockhash(instructions, payer.pubkey(), recent),
                              recent)
    return SignedTransfer(str(transaction.signatures[0]),
                          base64.b64encode(bytes(transaction)).decode(), last_valid_block_height)


def alert(message: str, **detail) -> None:
    logger.error("Treasury alert: %s %s", message, detail)
    url = get_settings().treasury_alert_webhook_url
    if url:
        try:
            httpx.post(
                url, json={"text": f"Root Cause treasury: {message}", **detail}, timeout=10
            ).raise_for_status()
        except httpx.HTTPError:
            logger.exception("Treasury alert webhook failed")
