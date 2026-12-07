import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

from .domain import TradingError


def ledger_directory(data_dir: Path, mode: str) -> Path:
    return data_dir / ("paper-toss" if mode == "paper" else mode)


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path("data")
    model: str = "qwen3:8b"
    strategy_profile: str = "day-trader-swing"
    trading_style: str = "swing"
    day_interval_minutes: int = 5
    ollama_url: str = "http://127.0.0.1:11434"
    candidate_count: int = 50
    interval_minutes: int = 30
    quote_max_age: int = 60
    ai_timeout: float = 180.0
    client_id: str = ""
    client_secret: str = ""
    account_seq: str = ""

    @classmethod
    def load(cls) -> "Settings":
        load_dotenv(Path.cwd() / ".env", override=False)
        try:
            result = cls(
                data_dir=Path(os.getenv("TRADER_DATA_DIR", "data")),
                model=os.getenv("OLLAMA_MODEL", "qwen3:8b"),
                strategy_profile=os.getenv("TRADER_STRATEGY_PROFILE", "day-trader-swing"),
                trading_style=os.getenv("TRADING_STYLE", "swing"),
                day_interval_minutes=int(os.getenv("DAY_CHECK_INTERVAL_MINUTES", "5")),
                ollama_url=os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/"),
                candidate_count=int(os.getenv("CANDIDATE_COUNT", "50")),
                interval_minutes=int(os.getenv("CHECK_INTERVAL_MINUTES", "30")),
                quote_max_age=int(os.getenv("QUOTE_MAX_AGE_SECONDS", "60")),
                ai_timeout=float(os.getenv("AI_TIMEOUT_SECONDS", "180")),
                client_id=os.getenv("TOSS_CLIENT_ID", ""),
                client_secret=os.getenv("TOSS_CLIENT_SECRET", ""),
                account_seq=os.getenv("TOSS_ACCOUNT_SEQ", ""),
            )
        except ValueError as exc:
            raise TradingError("설정의 숫자 값을 확인하세요.") from exc
        parsed = urlparse(result.ollama_url)
        if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise TradingError("Ollama는 로컬 HTTP 주소만 사용할 수 있습니다.")
        if parsed.username or parsed.password or parsed.query or parsed.path not in {"", "/"}:
            raise TradingError("Ollama 주소에 경로·인증 정보를 넣을 수 없습니다.")
        if ":cloud" in result.model or not result.model:
            raise TradingError("로컬 모델 이름을 지정하세요.")
        if not 1 <= result.candidate_count <= 200 or not 1 <= result.interval_minutes <= 1440:
            raise TradingError("후보 수는 1~200, 점검 주기는 1~1440분입니다.")
        if not 1 <= result.quote_max_age <= 300 or not 1 <= result.ai_timeout <= 1800:
            raise TradingError("시세 유효시간 또는 AI 제한시간 설정을 확인하세요.")
        if result.strategy_profile not in {"base", "day-trader-swing"}:
            raise TradingError("판단 지침은 base 또는 day-trader-swing을 선택하세요.")
        if (
            result.trading_style not in {"swing", "day", "both"}
            or not 1 <= result.day_interval_minutes <= 5
        ):
            raise TradingError("매매 방식은 swing/day/both, 단타 점검 주기는 1~5분입니다.")
        return result

    @property
    def cycle_minutes(self) -> int:
        return self.day_interval_minutes if self.trading_style == "day" else self.interval_minutes

    def require_toss(self, account: bool = True) -> None:
        if not self.client_id or not self.client_secret:
            raise TradingError(".env에 TOSS_CLIENT_ID와 TOSS_CLIENT_SECRET을 설정하세요.")
        payment_prefixes = ("test_gck", "live_gck", "test_gsk", "live_gsk", "test_ck", "test_sk")
        if self.client_id.startswith(payment_prefixes) or self.client_secret.startswith(
            payment_prefixes
        ):
            raise TradingError(
                "토스페이먼츠 결제 키입니다. 토스증권 Open API의 Client ID와 Secret을 사용하세요."
            )
        if account and (not self.account_seq.isdigit() or int(self.account_seq) < 1):
            raise TradingError(".env에 실제 계좌의 TOSS_ACCOUNT_SEQ를 설정하세요.")
