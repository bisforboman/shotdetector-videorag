using Microsoft.Extensions.AI;
using Microsoft.Extensions.DataIngestion;
using Xunit;

namespace VideoRag.Tests;

/// <summary>Stills MEDI's enricher leaves without a caption: asked for again one by one, and reported.</summary>
public class CaptionTests
{
    [Fact]
    public async Task ABatchWithTheWrongNumberOfCaptionsIsRetriedStillByStill()
    {
        var chat = new Model(batch: """{"data":["only one"]}""", single: n => $" Caption {n} ");

        var (document, report) = await Caption(chat, stills: 3);

        Assert.Equal(["Caption 1", "Caption 2", "Caption 3"], Texts(document));
        Assert.Equal(new CaptionReport(3, 3, 0), report);
        Assert.Equal([3, 1, 1, 1], chat.Images);
    }

    [Fact]
    public async Task NothingIsAskedAgainWhenTheBatchIsRight()
    {
        var chat = new Model(batch: """{"data":["a","b","c"]}""", single: _ => throw new InvalidOperationException("not needed"));

        var (document, report) = await Caption(chat, stills: 3);

        Assert.Equal(["a", "b", "c"], Texts(document));
        Assert.Equal(new CaptionReport(3, 0, 0), report);
        Assert.Equal([3], chat.Images);
    }

    [Fact]
    public async Task OneFailedOrEmptyAnswerLeavesOnlyItsStillWithout()
    {
        var chat = new Model(batch: """{"data":[]}""", single: n => n switch { 1 => throw new HttpRequestException("refused"), 3 => " ", _ => $"Caption {n}" });

        var (document, report) = await Caption(chat, stills: 4);

        Assert.Equal([null, "Caption 2", null, "Caption 4"], Texts(document));
        Assert.Equal((4, 4, 2, "refused"), (report!.Stills, report.Retried, report.Missing, report.Error?.Message));
    }

    [Fact]
    public async Task FailuresInARowEndTheRetries()
    {
        var chat = new Model(batch: """{"data":[]}""", single: _ => throw new HttpRequestException("down"));

        var (_, report) = await Caption(chat, stills: 5);

        Assert.Equal((5, CaptionRetry.MaxFailures, 5, "down"), (report!.Stills, report.Retried, report.Missing, report.Error?.Message));
        Assert.Equal(1 + CaptionRetry.MaxFailures, chat.Images.Count);
    }

    [Fact]
    public async Task ADocumentWithoutStillsHasNoReport()
    {
        var chat = new Model(batch: "", single: _ => "");
        var (_, report) = await Caption(chat, stills: 0);
        Assert.Null(report);
        Assert.Empty(chat.Images);
    }

    static IEnumerable<string?> Texts(IngestionDocument document) => document.EnumerateContent().OfType<IngestionDocumentImage>().Select(i => i.AlternativeText);

    /// <summary>MEDI's enricher and then the retry, as <see cref="VideoIndex"/> runs them.</summary>
    static async Task<(IngestionDocument, CaptionReport?)> Caption(IChatClient chat, int stills)
    {
        var document = new IngestionDocument("video");
        var section = new IngestionDocumentSection();
        section.Elements.Add(new IngestionDocumentParagraph("Shot 1."));
        for (int i = 1; i <= stills; i++)
            section.Elements.Add(new IngestionDocumentImage($"![{i}]({i}.jpg)") { Content = new byte[] { (byte)i }, MediaType = "image/jpeg" });
        document.Sections.Add(section);

        CaptionReport? report = null;
        document = await new ImageAlternativeTextEnricher(new EnricherOptions(chat)).ProcessAsync(document);
        document = await new CaptionRetry(chat, (_, r) => report = r).ProcessAsync(document);
        return (document, report);
    }

    /// <summary>A vision model: <paramref name="batch"/> for a request with a JSON schema, <paramref name="single"/> of the still's number for one without.</summary>
    sealed class Model(string batch, Func<int, string> single) : IChatClient
    {
        /// <summary>Each request's number of images.</summary>
        public List<int> Images { get; } = [];

        public Task<ChatResponse> GetResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null, CancellationToken cancellationToken = default)
        {
            var images = messages.SelectMany(m => m.Contents).OfType<DataContent>().ToList();
            Images.Add(images.Count);
            string text = options?.ResponseFormat is ChatResponseFormatJson ? batch : single(images[0].Data.Span[0]);
            return Task.FromResult(new ChatResponse(new ChatMessage(ChatRole.Assistant, text)));
        }

        public IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null, CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public object? GetService(Type serviceType, object? serviceKey = null) => null;

        public void Dispose()
        {
        }
    }
}
