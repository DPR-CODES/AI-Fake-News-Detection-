"""
Generate a realistic 1000-sample fake news dataset with proper variations
This creates diverse, realistic fake and real news articles that the model can learn from
"""

import pandas as pd
import random
import os

# Set seed for reproducibility
random.seed(42)

class RealisticNewsGenerator:
    """Generate realistic fake and real news with proper patterns"""
    
    def __init__(self):
        self.fake_titles = [
            "EXCLUSIVE: Hidden truth about {topic}!",
            "You won't believe what {person} just revealed",
            "Scientists warn: This is devastating for {subject}",
            "{Subject} industry fears this discovery",
            "Shocking evidence: {claim}",
            "This breakthrough could change EVERYTHING",
            "Breaking: {Person} admits to {action}",
            "Incredible: {claim} discovered by accident",
            "Alert: {claim} being covered up",
            "{Claim} - They don't want you to know",
            "Unbelievable: {claim}",
            "This will SHOCK you: {claim}",
            "The truth about {topic} they're hiding",
            "Emergency: {claim}",
            "{Claim} spreading rapidly",
            "WARNING: {claim}",
            "Insiders reveal: {claim}",
            "URGENT: {claim}",
            "You need to see this: {claim}",
            "This video is being removed for a reason",
        ]
        
        self.fake_bodies = [
            "Sources close to {subject} say {claim}. The mainstream media refuses to cover this story. Do your own research!",
            "Multiple anonymous insiders confirm {claim}. Wake up sheeple! They're hiding the truth from you.",
            "This explains everything! {Claim} has been happening since {year}. The government knows but won't tell.",
            "People are waking up to {claim}. Share this before it gets deleted!",
            "{Claim} according to leaked documents nobody is talking about.",
            "This shocking evidence proves {claim}. Why isn't this on the news???",
            "We've been lied to about {subject}. {Claim} is the real story.",
            "Our sources cannot reveal their names, but they confirmed {claim}.",
            "{Claim} - the elites don't want this information public!",
            "This is the most important discovery of our time and nobody cares!",
            "Former insiders come forward: {claim}. This changes everything.",
            "The cover-up is real! {Claim} and they know it.",
            "This one simple fact proves {claim}. Doctors hate it!",
            "Connect the dots: {claim}. It all makes sense now.",
            "Underground networks report {claim}. This needs to go viral!",
            "{Claim}!!! Nobody is talking about this!!!",
            "The deep state doesn't want you knowing about {claim}.",
            "This is 100% real. {Claim}. Why is the media silent?",
            "Evidence is mounting that {claim}. The truth is finally coming out.",
            "This video proof shows {claim}. Watch before it's removed!",
        ]
        
        self.real_titles = [
            "New research reveals insights into {topic}",
            "{Journal} publishes study on {subject}",
            "Health officials report update on {topic}",
            "Market analysis: {subject} shows {direction}",
            "{Organization} releases annual report",
            "Scientists examine {topic} in new study",
            "Government agency provides {subject} data",
            "University researchers find {topic} evidence",
            "Industry report: {subject} trends analyzed",
            "Health professionals discuss {topic}",
            "Economic data shows {subject} patterns",
            "Study examines relationship between {topic} and {subject}",
            "New findings on {topic} published",
            "Experts weigh in on {subject}",
            "Report: {subject} statistics updated",
            "Research on {topic} yields results",
            "Officials announce {topic} initiative",
            "Analysis of {subject} completed",
            "Scientists report progress in {topic}",
            "Industry standards updated for {subject}",
        ]
        
        self.real_bodies = [
            "According to the study published in {journal}, researchers found that {claim}. The findings were based on analysis of {number} subjects over {period}. Lead researcher {name} stated the implications are significant for {field}.",
            "A comprehensive analysis by {organization} reveals that {claim}. Data collected from {source} indicates {fact}. Experts suggest this may impact {area}.",
            "Recent research at {institution} examined {topic}. Results show {fact}. The study included {number} participants from various demographics.",
            "Government data released today indicates {claim}. The report analyzed {source} spanning {period}. Officials note these findings align with previous research.",
            "A new peer-reviewed study suggests {claim}. Researchers used {method} to examine {subject}. The work builds on previous findings from {year}.",
            "Industry experts report that {claim} based on quarterly analysis. Data from {number} companies showed {pattern}. Analysts expect this trend to continue.",
            "Health officials released updated guidelines following research showing {claim}. The recommendations are based on analysis of {source}. Patients should consult healthcare providers for specifics.",
            "Academic researchers presenting at {conference} demonstrated that {claim}. The methodology involved {method}. These results provide additional evidence for the current understanding of {field}.",
            "Market analysis indicates {claim}. Based on {source}, {fact}. Financial experts attribute this to {reason}.",
            "According to the official statement, {organization} confirmed that {claim}. The decision was made following consultation with {source}. Implementation is scheduled for {timeframe}.",
        ]
        
        self.topics = ["climate change", "technology", "healthcare", "economics", "politics", 
                      "education", "environment", "science", "pharma", "finance"]
        self.subjects = ["regulations", "trends", "data", "findings", "statistics", 
                        "analysis", "patterns", "impacts", "reports", "policies"]
        self.claims_fake = [
            "they control your mind through 5G",
            "hidden cures exist but are suppressed",
            "the truth has been covered up for decades",
            "this explains everything that's been happening",
            "leaked documents prove the conspiracy",
            "whistleblowers confirm the story",
            "this will destroy their plans",
            "nobody is talking about this",
            "this is bigger than you think",
            "wake up to the real truth",
        ]
        self.claims_real = [
            "populations showed measurable improvements",
            "new evidence supports current understanding",
            "findings contribute to ongoing research",
            "data suggests correlation with previous studies",
            "analysis reveals important relationships",
            "results demonstrate effectiveness",
            "patterns indicate significant trends",
            "research supports existing theories",
            "evidence indicates causation",
            "findings have practical applications",
        ]
        self.years = list(range(2015, 2025))
        self.periods = ["2 years", "3 years", "5 years", "6 months", "1 year", "18 months"]
        self.journals = ["Nature", "Science", "The Lancet", "JAMA", "Cell", "PNAS", 
                        "Journal of Medicine", "Research Review", "Scientific Monthly"]
        self.organizations = ["CDC", "FDA", "WHO", "NIH", "EPA", "DOE", "NOAA"]
        self.institutions = ["Harvard", "MIT", "Stanford", "Oxford", "Cambridge", 
                            "Berkeley", "Yale", "Princeton", "UCSF"]
        self.people = ["Dr. Johnson", "Dr. Smith", "Prof. Williams", "Dr. Chen", 
                      "Dr. Patel", "Dr. Anderson", "Prof. Martinez", "Dr. Lee"]
        self.fields = ["medicine", "environmental science", "technology", "economics", 
                      "nutrition", "psychology", "biology", "physics"]
        self.numbers = [50, 100, 200, 500, 1000, 5000, 10000]
        self.sources = ["government databases", "clinical trials", "surveys", "industry reports", 
                       "cross-sectional studies", "longitudinal studies"]
        self.methods = ["randomized controlled trials", "meta-analysis", "longitudinal analysis", 
                       "statistical modeling", "peer review"]
        self.reasons = ["increased demand", "regulatory changes", "technological advancement", 
                       "market consolidation"]
        self.timeframes = ["2024", "2025", "Q1 2024", "next quarter"]
        self.areas = ["public health", "the economy", "industries", "consumer behavior"]
        self.directions = ["growth", "decline", "recovery", "slowdown"]
        
    def generate_fake_article(self):
        """Generate a realistic fake news article"""
        title_template = random.choice(self.fake_titles)
        body_template = random.choice(self.fake_bodies)
        
        # Prepare common values to use in both title and body
        topic = random.choice(self.topics)
        person = random.choice(self.people)
        subject = random.choice(self.subjects)
        claim = random.choice(self.claims_fake)
        year = random.choice(self.years)
        
        try:
            title = title_template.format(
                topic=topic,
                person=person,
                subject=subject,
                claim=claim,
                Subject=subject.capitalize(),
                Claim=claim.capitalize(),
                Person=person,
                action="admitted to covering something up",
                year=year
            )
        except KeyError:
            # Use safe format in case placeholder not in this template
            title = title_template
        
        try:
            body = body_template.format(
                subject=subject,
                claim=claim,
                year=year,
                Claim=claim.capitalize()
            )
        except KeyError:
            body = body_template
        
        return title, body
    
    def generate_real_article(self):
        """Generate a realistic real news article"""
        title_template = random.choice(self.real_titles)
        body_template = random.choice(self.real_bodies)
        
        # Prepare common values
        title_topic = random.choice(self.topics)
        title_subject = random.choice(self.subjects)
        
        try:
            title = title_template.format(
                topic=title_topic,
                journal=random.choice(self.journals),
                subject=title_subject,
                direction=random.choice(self.directions),
                Organization=random.choice(self.organizations)
            )
        except KeyError:
            title = title_template
        
        try:
            body = body_template.format(
                journal=random.choice(self.journals),
                claim=random.choice(self.claims_real),
                number=random.choice(self.numbers),
                period=random.choice(self.periods),
                name=random.choice(self.people),
                field=random.choice(self.fields),
                organization=random.choice(self.organizations),
                source=random.choice(self.sources),
                institution=random.choice(self.institutions),
                topic=title_topic,
                fact=random.choice(self.claims_real),
                subject=title_subject,
                method=random.choice(self.methods),
                conference="the Global Science Conference",
                pattern=random.choice(self.directions),
                source_name=random.choice(self.sources),
                reason=random.choice(self.reasons),
                timeframe=random.choice(self.timeframes),
                area=random.choice(self.areas)
            )
        except KeyError:
            body = body_template
        
        return title, body
    
    def generate_dataset(self, num_samples=1000):
        """Generate dataset with balanced fake and real news"""
        print(f"Generating {num_samples} realistic news articles...")
        
        data = []
        
        # Generate fake news (50% of dataset)
        for i in range(num_samples // 2):
            title, text = self.generate_fake_article()
            data.append({'title': title, 'text': text, 'label': 0})
            if (i + 1) % 100 == 0:
                print(f"  Generated {i + 1} fake articles...")
        
        # Generate real news (50% of dataset)
        for i in range(num_samples // 2):
            title, text = self.generate_real_article()
            data.append({'title': title, 'text': text, 'label': 1})
            if (i + 1) % 100 == 0:
                print(f"  Generated {i + 1} real articles...")
        
        # Shuffle dataset
        random.shuffle(data)
        
        # Create DataFrame
        df = pd.DataFrame(data)
        
        # Save to CSV
        csv_path = 'fake_real_news.csv'
        df.to_csv(csv_path, index=False)
        print(f"\n✓ Dataset saved to {csv_path}")
        print(f"  Total articles: {len(df)}")
        print(f"  Fake news: {len(df[df['label'] == 0])}")
        print(f"  Real news: {len(df[df['label'] == 1])}")
        
        return df

if __name__ == "__main__":
    generator = RealisticNewsGenerator()
    df = generator.generate_dataset(num_samples=1000)
    print("\nDataset is ready for training!")
