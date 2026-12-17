"""Transform stage implementation for the ETL pipeline."""

import logging
import time
from datetime import datetime
from typing import Any, List, Optional, Tuple

from ..classify import Categorize, calculate_confidence, classify_email
from ..email_processor import EmailProcessor
from ..llm_service import LLMService
from ..progress import SmartBar
from .base import EmailRecord, EnrichedEmailRecord, PipelineContext, PipelineStage
from .config import TransformConfig

logger = logging.getLogger(__name__)


class TransformStage(PipelineStage):
    """Handles email categorization and enrichment."""

    def __init__(
        self,
        config: TransformConfig,
        llm_service: Optional[LLMService] = None,
        email_processor: Optional[EmailProcessor] = None,
    ):
        """Initialize the transform stage.

        Args:
            config: Transform stage configuration.
            llm_service: Optional LLMService instance. If not provided, creates a new one.
            email_processor: Optional EmailProcessor instance. If not provided, creates a new one.
        """
        super().__init__()
        self.config = config
        self.llm_service = llm_service or LLMService(
            categories=config.categories,
            max_content_length=config.max_content_length,
            service=config.llm_service,
            model=config.model,
            gpt_oss_reasoning=config.gpt_oss_reasoning,
            temperature=config.temperature,
            timeout=config.timeout,
            system_prompt=config.system_prompt,
            user_prompt=config.user_prompt,
        )
        self.email_processor = email_processor or EmailProcessor()

    def execute(
        self, input_data: List[EmailRecord], context: PipelineContext
    ) -> List[EnrichedEmailRecord]:
        """Transform emails by adding categorization."""
        if not input_data:
            logger.info("No emails to transform")
            return []

        logger.debug(f"Starting transformation of {len(input_data)} emails")
        start_time = datetime.now()

        enriched_emails = []
        success_count = 0
        error_count = 0

        bar = SmartBar("Categorizing...", max=len(input_data), initial_eta_seconds=8.0 * len(input_data))
        bar.start()
        for email in input_data:
            try:
                if context.preview_mode:
                    logger.info(f"PREVIEW: Would categorize email {email.id}: {email.subject}")
                    # Create a mock enriched email for preview
                    enriched = EnrichedEmailRecord(
                        **email.__dict__,
                        category="[Preview Mode]",
                        explanation="[Preview Mode - No actual categorization]",
                        confidence=0.0,
                        processing_time=0.0,
                    )
                else:
                    # dry_run still runs real categorization (sender-shortcut/LLM) so the
                    # would-apply summary reflects real decisions; it just never writes.
                    enriched = self._categorize_email(email, context)

                enriched_emails.append(enriched)
                success_count += 1

            except Exception as e:
                error_count += 1
                error_msg = f"Failed to categorize email {email.id}: {e}"
                logger.error(error_msg)
                context.add_error(error_msg)

                if self.config.skip_on_error:
                    continue
                elif not context.config.continue_on_error:
                    raise

            finally:
                bar.next()

        bar.finish()

        # Update metrics
        elapsed = (datetime.now() - start_time).total_seconds()
        self.metrics["emails_transformed"] = success_count
        self.metrics["transformation_errors"] = error_count
        self.metrics["transformation_time"] = elapsed

        context.add_metric("transform_success_count", success_count)
        context.add_metric("transform_error_count", error_count)
        context.add_metric("transform_time", elapsed)

        logger.info(
            f"Transformed {success_count} emails in {elapsed:.2f} seconds ({error_count} errors)"
        )

        return enriched_emails

    def _categorize_email(
        self, email: EmailRecord, context: PipelineContext
    ) -> EnrichedEmailRecord:
        """Categorize a single email (the logic lives in email_labeler.classify)."""
        start_time = time.time()

        categorize: Categorize
        if context.test_mode:
            # In test mode, use a mock categorization
            def categorize(_content: str) -> Tuple[str, str]:
                return "Test Category", "Test mode - mock categorization"
        else:
            categorize = self.llm_service.categorize_email

        decision = classify_email(
            email,
            self.config,
            categorize,
            strip=self.email_processor.strip_html,
            count=context.increment_metric,
        )

        return EnrichedEmailRecord(
            **email.__dict__,
            category=decision.category,
            explanation=decision.explanation,
            confidence=decision.confidence,
            processing_time=time.time() - start_time,
        )

    @staticmethod
    def _calculate_confidence(category: str, explanation: str) -> float:
        """Confidence score (see email_labeler.classify.calculate_confidence)."""
        return calculate_confidence(category, explanation)

    def validate_input(self, input_data: Any) -> bool:
        """Validate stage input."""
        if not isinstance(input_data, list):
            return False

        # Check if all items are EmailRecord instances
        for item in input_data:
            if not isinstance(item, EmailRecord):
                return False

        return True
