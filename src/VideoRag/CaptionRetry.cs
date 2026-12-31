using Microsoft.Extensions.AI;
using Microsoft.Extensions.DataIngestion;

namespace VideoRag;

/// <summary>
/// How a video's stills got their captions: <paramref name="Stills"/> in all, <paramref name="Retried"/> asked for again
/// one by one, <paramref name="Missing"/> still without one, and the last failed request's <paramref name="Error"/>.
/// </summary>
public sealed record CaptionReport(int Stills, int Retried, int Missing, Exception? Error = null);

/// <summary>
/// Captions the stills <see cref="ImageAlternativeTextEnricher"/> left without one, after it. The enricher asks for a
/// batch's captions as one JSON list, and when the list's length isn't the batch's (small local models), or the request
/// fails, it only logs that and leaves the whole batch without. Here each such still is asked for alone, in plain text:
/// no list to get wrong. No requests when the enricher captioned them all. A failed request doesn't fail the video, and
/// <see cref="MaxFailures"/> in a row end the retries (the service is down, or the key is wrong).
/// </summary>
/// <param name="chat">The vision model.</param>
/// <param name="report">Called once per document that has stills.</param>
public sealed class CaptionRetry(IChatClient chat, Action<IngestionDocument, CaptionReport>? report = null) : IngestionDocumentProcessor
{
    /// <summary>Failed requests in a row after which the remaining stills are left without a caption.</summary>
    public const int MaxFailures = 2;

    const string Prompt = "Write a detailed alternative text for this image with fewer than 50 words. Answer with the text only.";

    public override async Task<IngestionDocument> ProcessAsync(IngestionDocument document, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(document);
        var stills = document.EnumerateContent().OfType<IngestionDocumentImage>()
            .Where(i => i.Content is { Length: > 0 } && i.MediaType is not null).ToList();
        if (stills.Count == 0)
            return document;

        int retried = 0, failures = 0;
        Exception? error = null;
        foreach (var still in stills.Where(IsMissing))
        {
            if (failures == MaxFailures)
                break;
            retried++;
            try
            {
                var message = new ChatMessage(ChatRole.User, [new TextContent(Prompt), new DataContent(still.Content!.Value, still.MediaType!)]);
                var response = await chat.GetResponseAsync([message], cancellationToken: cancellationToken).ConfigureAwait(false);
                if (response.Text.Trim() is { Length: > 0 } caption)
                    still.AlternativeText = caption;
                failures = 0;
            }
            catch (Exception e) when (!cancellationToken.IsCancellationRequested)
            {
                error = e;
                failures++;
            }
        }

        report?.Invoke(document, new(stills.Count, retried, stills.Count(IsMissing), error));
        return document;
    }

    static bool IsMissing(IngestionDocumentImage image) => string.IsNullOrWhiteSpace(image.AlternativeText);
}
