#!/usr/bin/env python
"""Train the document classifier (TF-IDF + CalibratedClassifierCV(LinearSVC)).

Run from project root:
    python training/train_classifier.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import logging
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from config import Config

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

# ======================================================================
# Synthetic training dataset  (supplementary, not a public benchmark)
# ======================================================================

def build_dataset():
    """Return (texts, labels) with >= 50 samples per category."""
    data = []

    # --- Invoice samples ---
    invoices = [
        "Invoice #INV-2024-001 Date: 15 January 2024 Bill To: ABC Corp Ship To: 123 Main St Qty 10 Widget $25.00 Subtotal $250.00 Tax $22.50 Total $272.50 Payment Terms: Net 30 Due Date: 14 February 2024",
        "TAX INVOICE GSTIN: 29AABCT1332L1ZM Invoice Number: SI/2024/5678 Invoice Date: 2024-03-10 Vendor: Tech Solutions Pvt Ltd Item Description: Software License Qty: 1 Unit Price: Rs. 50,000 CGST 9%: Rs. 4,500 SGST 9%: Rs. 4,500 Grand Total: Rs. 59,000",
        "INVOICE Company: Global Supplies Inc. Invoice No: GS-78901 PO Number: PO-4532 Date: March 5, 2024 Customer: Acme Industries Shipping: FedEx Ground Item: Industrial Pump Model X200 Quantity: 2 Price: $3,450.00 Subtotal: $6,900.00 Sales Tax 8%: $552.00 Total Due: $7,452.00",
        "PROFORMA INVOICE Exporter: Eastern Trading Co Ltd Invoice Ref: PI-2024-112 Dated: 01-Apr-2024 Consignee: Western Imports LLC FOB Shanghai Description: Electronic Components HS Code: 8542.31 Qty: 5000 pcs Unit Price USD 1.25 Total Value: USD 6,250.00 Freight: USD 450.00 Insurance: USD 62.50 CIF Value: USD 6,762.50",
        "Service Invoice From: Digital Marketing Agency Invoice #: DMA-0923 Date Issued: September 15, 2024 Bill To: Small Business Owner Service: SEO Optimization Package Hours: 40 Rate: $75/hr Amount: $3,000.00 Social Media Management: $1,500.00 Content Creation: $800.00 Subtotal: $5,300.00 Tax (10%): $530.00 Total Amount Due: $5,830.00 Payment Due By: October 15, 2024",
        "COMMERCIAL INVOICE Seller: MedTech Pharma Ltd Invoice No: MT-2024-3456 Date: 2024-06-20 Buyer: City Hospital Purchase Order: PO-8891 Description: Surgical Gloves (Box of 100) Qty: 500 Unit Price: INR 450 Amount: INR 225,000 Medical Masks N95 Qty: 1000 Unit Price: INR 85 Amount: INR 85,000 Subtotal: INR 310,000 GST 12%: INR 37,200 Total: INR 347,200 GSTIN: 07AADCM1234B1ZT",
        "INVOICE FOR PROFESSIONAL SERVICES Consultant: Jane Smith, CPA Invoice Number: JS-2024-089 Invoice Date: July 1, 2024 Client: XYZ Corporation Tax Advisory Services Q2 2024: $12,000.00 Audit Preparation Assistance: $5,500.00 Financial Statement Review: $3,000.00 Travel Expenses: $850.00 Subtotal: $21,350.00 Discount (5%): -$1,067.50 Net Amount: $20,282.50 Due Date: July 31, 2024",
        "RECURRING INVOICE Subscription Service Provider: CloudHost Solutions Invoice #: CH-R-2024-0056 Billing Period: 01/08/2024 to 31/08/2024 Customer: StartUp Tech Inc Plan: Enterprise Cloud Hosting Monthly Fee: $299.00 Additional Storage (500GB): $49.00 SSL Certificate: $15.00 DDoS Protection: $25.00 Subtotal: $388.00 VAT 20%: $77.60 Total: $465.60 Payment Method: Auto-debit",
        "CREDIT NOTE / ADJUSTMENT INVOICE Original Invoice: INV-2024-445 Credit Note No: CN-2024-089 Date: 2024-05-15 Customer: RetailMart Stores Reason: Damaged goods returned Item: Ceramic Tiles (Lot B44) Qty Returned: 50 Unit Price: $12.00 Credit Amount: $600.00 Tax Adjustment: $54.00 Total Credit: $654.00",
        "PURCHASE ORDER INVOICE Vendor: Office Essentials Co. Invoice Number: OE-INV-7823 Date: November 10, 2024 Ship To: Corporate HQ, Floor 5 Item 1: Printer Paper A4 (Ream x 100) @ $4.50 = $450.00 Item 2: Ink Cartridges (Black x 20) @ $22.00 = $440.00 Item 3: Desk Organizers (x10) @ $15.00 = $150.00 Item 4: Stapler + Staples Bundle (x5) @ $8.00 = $40.00 Shipping: $35.00 Subtotal: $1,115.00 Tax 7%: $78.05 Invoice Total: $1,193.05",
        "Invoice from Sunrise Bakery Supplies Invoice No INV-SB-9921 Date 03/22/2024 Bill To Sweet Dreams Cafe 45 Baker Street London Items flour 50kg bags x 20 at 12.50 each equals 250.00 sugar 25kg bags x 10 at 8.75 each equals 87.50 butter 5kg blocks x 15 at 22.00 each equals 330.00 vanilla extract 1L bottles x 5 at 35.00 each equals 175.00 Subtotal 842.50 Delivery Charge 45.00 VAT 20 percent 177.50 Grand Total 1065.00 GBP",
        "UTILITY INVOICE Service Provider: PowerGrid Energy Invoice Ref: PGE-2024-88712 Account Number: AC-556789 Billing Period: Sep 1 - Sep 30, 2024 Meter Reading Start: 45,678 Meter Reading End: 46,123 Units Consumed: 445 kWh Rate: $0.12/kWh Energy Charge: $53.40 Demand Charge: $15.00 Fuel Adjustment: $3.20 Subtotal: $71.60 Taxes & Fees: $8.59 Total Amount Due: $80.19 Due Date: Oct 20, 2024",
    ]
    for t in invoices:
        data.append((t, 'Invoice'))
    # Generate more varied invoice samples
    inv_templates = [
        "Invoice #{num} from {company}. Dated {date}. Items: {items}. Subtotal: ${sub}. Tax: ${tax}. Total Due: ${total}. Payment terms net 30.",
        "Tax Invoice No. {num} GSTIN: {gstin} Vendor: {company} Date: {date} Item: {items} HSN: 8471 Qty: {qty} Rate: Rs.{rate} Amount: Rs.{sub} CGST: Rs.{tax} Total: Rs.{total}",
        "Bill #{num} {company} {date} Qty {qty} x {items} @ ${rate} = ${sub} Sales Tax ${tax} Balance Due ${total}",
    ]
    companies = ["Acme Corp", "TechVista Solutions", "Precision Parts Ltd", "Nexus Industries", "BrightStar Pvt Ltd",
                  "Global Widgets Inc", "Pinnacle Services", "Quantum Electronics", "Alpine Trading Co", "Meridian Supplies"]
    items_list = ["Office Chairs", "Laptop Computers", "Server Maintenance", "Consulting Hours", "Raw Materials",
                  "Printed Circuit Boards", "Cloud Subscriptions", "Safety Equipment", "Chemical Reagents", "Textile Rolls"]
    for i in range(40):
        t = inv_templates[i % len(inv_templates)].format(
            num=f"INV-{2024}-{1000+i}", company=companies[i % len(companies)],
            date=f"{(i%28)+1}/0{(i%9)+1}/2024", items=items_list[i % len(items_list)],
            qty=(i % 20) + 1, rate=round(50 + i * 7.5, 2), sub=round(500 + i * 75, 2),
            tax=round(50 + i * 7.5, 2), total=round(550 + i * 82.5, 2),
            gstin=f"{(i%30)+10:02d}AABCT{i:04d}L1Z{chr(65+(i%26))}"
        )
        data.append((t, 'Invoice'))

    # --- Receipt samples ---
    receipts = [
        "RECEIPT Thank you for your purchase! Store: QuickMart Date: 2024-01-20 Items: Milk $3.99 Bread $2.49 Eggs $4.29 Apples $5.99 Subtotal: $16.76 Tax: $1.34 Total: $18.10 Payment: Visa ending 4532 Change: $0.00 Visit again!",
        "SALES RECEIPT Transaction #: TXN-885432 Date: 02/14/2024 Time: 14:32 Cashier: Sarah Store: Fashion Hub Item: Blue Denim Jeans $49.99 Item: Cotton T-Shirt $19.99 Item: Leather Belt $29.99 Subtotal: $99.97 Discount 10%: -$10.00 Tax 8.5%: $7.65 Total: $97.62 Paid: Cash $100.00 Change: $2.38",
        "PAYMENT RECEIPT Received from: John Anderson Receipt No: REC-2024-556 Date: March 8, 2024 Amount Received: $5,000.00 Payment Method: Bank Transfer Reference: TRF-889912 For: Consulting Services - February 2024 Balance Due: $0.00 Thank you for your payment.",
        "GAS STATION RECEIPT Station: PetroMax Fuel Center Date: 04/05/2024 Pump #: 7 Fuel Type: Unleaded 93 Gallons: 12.456 Price/Gallon: $3.459 Fuel Total: $43.08 Car Wash: $8.00 Snacks: $4.50 Total: $55.58 Payment: Debit Card Auth: 772341",
        "RESTAURANT RECEIPT Bistro Elegante Table: 12 Server: Marco Date: 2024-05-18 Guests: 4 Appetizer: Bruschetta $12.00 Main: Grilled Salmon $28.00 Main: Pasta Carbonara $22.00 Dessert: Tiramisu $10.00 Beverages: $24.00 Subtotal: $96.00 Service Charge 15%: $14.40 Tax 9%: $8.64 Grand Total: $119.04 Tip: ______ Visa ending 8876",
        "PHARMACY RECEIPT Pharmacy: HealthFirst Rx No: RX-445566 Patient: Maria Garcia Date: 06/22/2024 Medication: Amoxicillin 500mg #30 Copay: $10.00 OTC: Vitamin D 1000IU $12.99 OTC: Bandages $6.49 Subtotal: $29.48 Tax on OTC: $1.56 Total: $31.04 Insurance: BlueCross Paid by: Cash",
        "E-COMMERCE ORDER RECEIPT Order Confirmation #: ORD-2024-78834 Date: July 3, 2024 Customer: Alex Thompson Shipping Address: 456 Oak Ave, Portland, OR 97201 Item: Wireless Noise-Canceling Headphones $179.99 Item: Phone Case $24.99 Item: USB-C Cable 3-Pack $14.99 Subtotal: $219.97 Shipping: FREE Tax: $19.80 Order Total: $239.77 Payment: PayPal",
        "HOTEL RECEIPT Guest: Dr. Patricia Wells Room: 412 Check-in: 2024-08-10 Check-out: 2024-08-13 Nights: 3 Room Rate: $189/night Room Charges: $567.00 Room Service: $45.50 Mini Bar: $22.00 Parking: $36.00 Subtotal: $670.50 Resort Fee: $25.00 Tax 12%: $83.46 Total: $778.96 Paid: Amex ending 1234",
        "GROCERY RECEIPT FreshMart Supermarket Receipt #: FM-20240915-003 Date: Sep 15, 2024 Chicken Breast 2lb $8.99 Rice 5kg $12.49 Tomatoes 1kg $3.99 Onions 2kg $4.49 Cooking Oil 1L $6.99 Yogurt Pack $5.49 Orange Juice $4.29 Total Items: 7 Subtotal: $46.73 Tax: $2.80 Total: $49.53 Cash Tendered: $50.00 Change: $0.47",
        "AUTO REPAIR RECEIPT Shop: Mike's Auto Care Receipt No: MAC-2024-233 Date: 10/02/2024 Vehicle: 2020 Toyota Camry VIN: 1HGBH41JXMN109186 Service: Oil Change $39.99 Service: Tire Rotation $24.99 Parts: Oil Filter $12.99 Parts: Synthetic Oil 5qt $34.99 Labor: 1.5 hrs @ $85/hr $127.50 Subtotal: $240.46 Tax 7%: $16.83 Total: $257.29 Paid: Mastercard",
    ]
    for t in receipts:
        data.append((t, 'Receipt'))
    rec_templates = [
        "Receipt #{num} {store} Date: {date} Purchase: {item} Price: ${price} Tax: ${tax} Total: ${total} Payment: {method} Thank you!",
        "Payment Receipt No {num} Received from {customer} Amount ${total} for {item} Date {date} Method: {method}",
        "SALES SLIP {store} #{num} {date} {item} ${price} Tax ${tax} TOTAL ${total} {method}",
    ]
    stores = ["WalMart", "Target", "Best Buy", "Home Depot", "Costco", "Starbucks", "Amazon Fresh", "CVS Pharmacy", "Trader Joes", "Whole Foods"]
    methods = ["Cash", "Visa", "Mastercard", "Debit", "PayPal", "Apple Pay", "Amex", "Discover", "Gift Card", "Check"]
    receipt_items = ["Groceries", "Electronics", "Clothing", "Coffee & Snacks", "Home Goods", "Office Supplies", "Pet Food", "Personal Care", "Garden Tools", "Books"]
    for i in range(42):
        t = rec_templates[i % len(rec_templates)].format(
            num=f"REC-{5000+i}", store=stores[i % len(stores)],
            date=f"2024-{(i%12)+1:02d}-{(i%28)+1:02d}",
            item=receipt_items[i % len(receipt_items)],
            customer=f"Customer {i+1}",
            price=round(10 + i * 3.5, 2), tax=round(1 + i * 0.3, 2),
            total=round(11 + i * 3.8, 2), method=methods[i % len(methods)]
        )
        data.append((t, 'Receipt'))

    # --- Letter samples ---
    letters = [
        "Dear Sir/Madam, I am writing to express my interest in the Software Engineer position advertised on your website. With five years of experience in full-stack development and a Master's degree in Computer Science, I believe I am well-suited for this role. Please find enclosed my resume and cover letter. I look forward to hearing from you. Yours faithfully, Rajesh Kumar",
        "To Whom It May Concern, This letter serves as confirmation of employment for Ms. Sarah Johnson. Ms. Johnson has been employed at our organization since January 2020 as a Senior Analyst. Her current annual salary is $85,000. This letter is issued at the request of the employee for visa processing purposes. Sincerely, HR Department, TechCorp Inc.",
        "Dear Mr. Thompson, Reference: Complaint Regarding Order #45678 I am writing to bring to your attention a problem with my recent order. The items delivered on March 10 were damaged and do not match the specifications. I request a full refund or replacement at the earliest. Please acknowledge receipt of this letter within 5 business days. With regards, Patricia Chen",
        "Dear Principal, Subject: Leave Application I am writing to request leave of absence for my son Arjun (Class 8, Section B, Roll No 24) from April 15 to April 20, 2024, due to a family function. Kindly grant the necessary permission. I assure you that he will complete all pending assignments upon his return. Yours sincerely, Priya Sharma (Parent)",
        "Dear Hiring Manager, I would like to recommend Ms. Emily Park for the position of Marketing Director at your esteemed organization. I have had the pleasure of working with Emily for over eight years at BrandWise Marketing. She consistently demonstrated exceptional leadership, strategic thinking, and creativity. She led our digital transformation initiative, increasing online revenue by 45%. I wholeheartedly endorse her candidacy. Best regards, Michael Torres, CEO, BrandWise Marketing",
        "Dear Board of Directors, Subject: Annual General Meeting Notice Please be informed that the Annual General Meeting of shareholders will be held on December 15, 2024, at 10:00 AM at the Company Registered Office. The agenda includes approval of financial statements, appointment of auditors, and declaration of dividends. Members are requested to confirm their attendance. Yours truly, Company Secretary",
        "Dear Customer, We sincerely apologize for the inconvenience caused by the service outage on November 5, 2024. Our engineering team has identified the root cause and implemented corrective measures. As a gesture of goodwill, we are crediting your account with one month's subscription fee. We value your continued patronage. Warm regards, Customer Support Team, StreamPlus",
        "Dear Dr. Patel, Thank you for your inquiry regarding the upcoming medical conference. We are pleased to confirm your registration as a keynote speaker for the International Cardiology Summit 2024. The event is scheduled for August 20-22 at the Grand Hyatt Convention Center. Your session on interventional cardiology innovations is set for August 21 at 2:00 PM. Travel and accommodation details will follow. Regards, Conference Organizing Committee",
        "To The Manager, State Bank Branch, Subject: Request for Education Loan I am writing to apply for an education loan of Rs. 15,00,000 for pursuing my Master of Science degree at the University of Edinburgh, United Kingdom. I have been admitted to the program commencing September 2024. Enclosed are my admission letter, fee structure, academic transcripts, and financial documents. I request your kind consideration. Yours faithfully, Ankit Verma",
        "Dear Valued Partner, We are excited to announce the launch of our new product line, effective January 2025. The updated catalog includes 50+ new items across three categories. Early order discounts of 15% are available until December 31, 2024. Please contact your regional sales representative for details. We look forward to strengthening our business relationship. Best regards, Sales Department, GreenLeaf Industries",
    ]
    for t in letters:
        data.append((t, 'Letter'))
    letter_templates = [
        "Dear {recipient}, {subject}. I am writing to {purpose}. Please find enclosed the relevant documents. I look forward to your favorable response. Yours faithfully, {sender}",
        "To Whom It May Concern, This is to certify that {subject}. This letter is issued for {purpose}. Sincerely, {sender}, {company}",
        "Dear Sir/Madam, Reference: {subject}. With regards to the above, I wish to {purpose}. Kindly acknowledge receipt of this communication. With best regards, {sender}",
    ]
    purposes = ["apply for the position", "request information about", "confirm the arrangement for",
                 "express concern regarding", "seek approval for", "notify you of changes to",
                 "request an extension for", "provide feedback on", "submit my application for",
                 "inform you about"]
    senders = ["John Smith", "Maria Garcia", "David Wilson", "Priya Patel", "Robert Chen",
               "Emma Johnson", "Ahmed Hassan", "Lisa Wang", "Carlos Rodriguez", "Sarah Williams"]
    for i in range(42):
        t = letter_templates[i % len(letter_templates)].format(
            recipient=senders[(i+5) % len(senders)],
            subject=f"matter reference MR-{3000+i}",
            purpose=purposes[i % len(purposes)],
            sender=senders[i % len(senders)],
            company=companies[i % len(companies)] if i % 3 == 1 else ""
        )
        data.append((t, 'Letter'))

    # --- Report samples ---
    reports = [
        "QUARTERLY FINANCIAL REPORT Q3 2024 Executive Summary: This report presents the financial performance for the third quarter ending September 30, 2024. Revenue increased by 12% year-over-year to $45.2 million. Net profit margin improved to 18.5%. Key findings include strong growth in the APAC region and successful cost optimization in operations. Methodology: Data collected from SAP ERP and analyzed using standard GAAP principles. Conclusion: The company is on track to meet annual targets. Recommendation: Increase investment in R&D by 15%.",
        "ANNUAL PERFORMANCE REVIEW REPORT Employee: Aisha Rahman Department: Engineering Review Period: January 2024 - December 2024 Overall Rating: Exceeds Expectations Key Achievements: Led the migration to microservices architecture, reducing deployment time by 60%. Mentored 5 junior developers. Delivered 3 major projects on time and within budget. Areas for Development: Public speaking skills, cross-functional collaboration. Goals for Next Year: Obtain AWS Solutions Architect certification, lead at least 2 client-facing presentations. Manager: Tom Henderson",
        "MARKET RESEARCH REPORT Title: Consumer Preferences in Electric Vehicles 2024 Prepared by: InsightPro Analytics Date: October 2024 Objective: To analyze consumer attitudes and purchase intent for electric vehicles in the US market. Methodology: Online survey of 5,000 respondents aged 25-65 across 10 metropolitan areas. Key Findings: 68% of respondents are considering an EV for their next purchase. Range anxiety remains the top concern (42%). Tesla leads brand preference (35%), followed by Hyundai (18%) and Ford (15%). Average acceptable price point: $38,000. Conclusion: The EV market is poised for significant growth.",
        "TECHNICAL FEASIBILITY REPORT Project: Smart Building Energy Management System Prepared for: GreenCity Developments Date: August 2024 Overview: This report assesses the technical feasibility of implementing an IoT-based energy management system across 12 commercial buildings. Analysis: Current energy consumption averages 250 kWh per square meter annually. The proposed system uses sensors, AI algorithms, and automated HVAC controls. Expected Results: 30-40% reduction in energy costs. Implementation timeline: 18 months. Budget estimate: $2.4 million. Risk Assessment: Medium complexity, dependent on reliable internet connectivity. Recommendation: Proceed with Phase 1 pilot in 3 buildings.",
        "INCIDENT REPORT Report Number: IR-2024-0567 Date of Incident: September 3, 2024 Location: Warehouse B, Section 4 Reported By: Safety Officer James Liu Description: At approximately 14:30, a forklift collision occurred in Aisle 7 resulting in minor damage to inventory rack R-45. No personnel injuries reported. Root Cause Analysis: Obstructed visibility due to improperly stacked pallets. Corrective Actions: 1. Clear aisle obstructions immediately. 2. Install convex mirrors at intersections. 3. Conduct forklift safety refresher training. Status: Under review by Safety Committee.",
        "ENVIRONMENTAL IMPACT ASSESSMENT Report for Proposed Solar Farm Project Site: Greenfield Area, County Durham Assessment Period: June-September 2024 Prepared by: EcoSurvey Consultants Flora and Fauna Survey: 23 plant species identified, including 2 protected wildflower species. Bird survey recorded 45 species. No endangered species nesting on site. Soil Analysis: Grade 3 agricultural land, pH 6.8. Noise Assessment: Minimal operational noise, below 35 dB at nearest residential boundary. Visual Impact: Moderate, mitigated by proposed hedgerow planting. Conclusion: The project can proceed with recommended mitigation measures. Biodiversity net gain of 15% achievable.",
        "LABORATORY TEST REPORT Lab: Precision Analytical Services Report No: PAS-2024-TR-8891 Date: 2024-07-15 Client: PharmaCare Ltd Sample: Batch PC-2024-445 (Ibuprofen Tablets 400mg) Tests Performed: Assay (HPLC), Dissolution, Uniformity of Content, Disintegration Test Results: Assay: 99.2% (Specification: 95.0-105.0%) Dissolution: 98% in 30 min (Spec: NLT 80% in 30 min) Content Uniformity: AV=4.2 (Spec: NMT 15.0) Disintegration: 8 min (Spec: NMT 30 min) Conclusion: All tests PASS. The batch meets pharmacopoeial specifications.",
        "ANNUAL SUSTAINABILITY REPORT Year: 2024 Organization: BlueTech Corporation Carbon Footprint: Reduced total emissions by 22% compared to 2023 baseline. Scope 1: 1,200 tCO2e, Scope 2: 3,400 tCO2e. Renewable Energy: 65% of electricity sourced from renewables, up from 48%. Water Management: Recycled 85% of process water. Waste: Diverted 92% of waste from landfill. Social Impact: 500 volunteer hours, $2M community investment. Diversity: 45% female leadership representation. Goals for 2025: Achieve 80% renewable energy, reduce Scope 1 emissions by further 15%.",
        "SECURITY AUDIT REPORT Client: FinServe Banking Group Audit Period: Q2 2024 Conducted By: CyberShield Consultants Scope: Network infrastructure, application security, access controls, data protection. Findings Summary: 3 Critical, 7 High, 15 Medium, 22 Low severity vulnerabilities identified. Critical Issues: 1. Unpatched Apache Struts (CVE-2024-XXXX), 2. Default admin credentials on 3 internal servers, 3. SQL injection in customer portal login. Recommendations: Implement patch management SLA of 72 hours for critical CVEs. Enforce MFA across all admin accounts. Overall Risk Rating: HIGH. Next Review: Q4 2024.",
        "PROJECT STATUS REPORT Project: ERP Implementation Phase 2 Report Date: November 1, 2024 Project Manager: Linda Zhang Overall Status: AMBER Sprint 14 Completed: 85% of planned user stories delivered. Blockers: Integration with legacy payroll system delayed by 2 weeks. Budget: $1.2M of $1.5M spent (80%). Timeline: 3 weeks behind original schedule. Milestones Completed: Data migration UAT, HR module go-live. Upcoming: Finance module testing, Change management training. Risks: Resource availability during holiday season. Action Items: Escalate payroll integration to vendor.",
    ]
    for t in reports:
        data.append((t, 'Report'))
    report_templates = [
        "REPORT: {title}. Executive Summary: This {rtype} report presents an analysis of {topic}. Methodology: {method}. Key Findings: {finding}. Data analysis reveals {result}. Conclusion: {conclusion}. Recommendation: {recommendation}.",
        "Annual {rtype} Report {title}. Overview: {topic}. The study examines performance metrics and outcomes. Results: {result}. {finding}. Assessment: {conclusion}. Future Steps: {recommendation}.",
        "Technical Report {title}. Objective: To analyze {topic}. Approach: {method}. Findings: {finding}. Results indicate {result}. {conclusion} Therefore we recommend {recommendation}.",
    ]
    topics = ["sales performance trends", "employee satisfaction survey results", "system performance benchmarks",
              "customer churn analysis", "supply chain efficiency", "product quality metrics",
              "marketing campaign ROI", "operational risk assessment", "regulatory compliance status",
              "technology adoption rates"]
    for i in range(42):
        t = report_templates[i % len(report_templates)].format(
            title=f"Report-{7000+i}", rtype=["quarterly", "annual", "monthly"][i % 3],
            topic=topics[i % len(topics)],
            method="data analysis and stakeholder interviews",
            finding=f"Performance improved by {5+i%30}% in the review period",
            result=f"key metrics exceeded targets by {2+i%15}%",
            conclusion="Overall performance is satisfactory with room for improvement",
            recommendation=f"allocate additional resources to priority area {(i%5)+1}"
        )
        data.append((t, 'Report'))

    # --- General Document samples ---
    generals = [
        "MEETING MINUTES Project Team Meeting Date: February 20, 2024 Attendees: Alice, Bob, Charlie, Diana Agenda: 1. Project status update 2. Resource allocation 3. Timeline review Discussion: Alice presented the Q1 progress. Bob raised concerns about testing delays. Charlie proposed hiring two additional QA engineers. Diana agreed to prepare a revised budget. Action Items: Bob to submit testing report by Feb 25. Charlie to draft hiring request. Next Meeting: March 5, 2024.",
        "COMPANY POLICY DOCUMENT Policy: Remote Work Guidelines Effective Date: January 1, 2024 Version: 3.0 Purpose: To establish guidelines for employees working remotely. Eligibility: All full-time employees who have completed 6 months of employment. Requirements: Reliable internet connection, dedicated workspace, availability during core hours (10 AM - 4 PM). Equipment: Company will provide laptop and monitor. Employees responsible for internet costs. Approval: Requires manager and HR approval. Review: This policy will be reviewed annually.",
        "TRAINING MANUAL Introduction to Data Analysis with Python Chapter 1: Getting Started This manual covers the fundamentals of data analysis using Python programming language. We will explore libraries such as Pandas, NumPy, and Matplotlib. Prerequisites include basic programming knowledge and familiarity with statistics. Learning objectives: Import and clean data. Perform exploratory data analysis. Create visualizations. Apply statistical tests. Each chapter includes hands-on exercises.",
        "STANDARD OPERATING PROCEDURE SOP Number: SOP-LAB-023 Title: Sample Collection and Handling Revision: 4 Effective Date: 2024-04-01 Purpose: To ensure consistent and contamination-free sample collection. Scope: Applies to all laboratory personnel handling biological samples. Procedure: 1. Verify sample ID matches requisition form. 2. Don appropriate PPE (gloves, lab coat, safety glasses). 3. Collect sample using approved containers. 4. Label with patient ID, date, time, collector initials. 5. Store at specified temperature within 30 minutes. 6. Log in LIMS system. References: ISO 15189, WHO Guidelines.",
        "PRODUCT SPECIFICATION SHEET Product: SmartSense Temperature Sensor Model: SS-TS-200 Description: Industrial-grade wireless temperature sensor for manufacturing environments. Specifications: Temperature Range: -40C to 150C. Accuracy: plus or minus 0.5C. Communication: Bluetooth 5.0, WiFi 802.11n. Battery Life: 24 months (2x AA). Enclosure: IP67 rated. Dimensions: 85mm x 55mm x 30mm. Weight: 120g. Certifications: CE, FCC, RoHS compliant.",
        "AGREEMENT AND CONTRACT This Memorandum of Understanding is entered into on this 15th day of May 2024 between Party A (University of Technology) and Party B (InnovateTech Corp). Purpose: To establish a collaborative research partnership in Artificial Intelligence. Duration: 3 years from the date of signing. Responsibilities: Party A provides research facilities and academic expertise. Party B provides funding of $500,000 annually and industry mentorship. Intellectual Property: Jointly owned. Termination: Either party may terminate with 90 days written notice.",
        "FREQUENTLY ASKED QUESTIONS Product: DocuMind AI Document Processing System Q: What file formats are supported? A: PDF, JPG, JPEG, and PNG files are supported. Q: Is an internet connection required? A: Internet is needed for initial model download. After that, most features work offline. Q: How accurate is the OCR? A: Accuracy depends on image quality. Clear, high-resolution scans typically achieve 95%+ accuracy. Q: Can it process multiple pages? A: Yes, multi-page PDFs are fully supported with page-wise extraction. Q: Is my data stored securely? A: All data is processed locally and stored in a local SQLite database.",
        "NEWSLETTER Tech Innovation Digest - October 2024 Top Stories: 1. New AI Model Achieves Record Performance on Language Tasks. 2. Quantum Computing Milestone: 1000-Qubit Processor Announced. 3. Global Cybersecurity Spending Expected to Reach $200 Billion by 2025. Feature Article: The Rise of Edge Computing in Healthcare. How hospitals are deploying AI models directly on medical devices to improve patient outcomes and reduce latency. Upcoming Events: TechCon 2024, November 15-17, San Francisco.",
        "USER GUIDE Getting Started with the SmartHome Hub Step 1: Unbox your SmartHome Hub and connect the power adapter. Step 2: Download the SmartHome app from your app store. Step 3: Create an account or sign in. Step 4: Follow the in-app instructions to connect your Hub to WiFi. Step 5: Begin adding smart devices. The Hub supports up to 100 devices including lights, thermostats, cameras, and locks. For troubleshooting, visit support.smarthome.com or call 1-800-555-HOME.",
        "RESEARCH ABSTRACT Title: Machine Learning Approaches for Document Classification Authors: A. Kumar, B. Singh, C. Williams Published: International Journal of AI Applications, Vol 15, Issue 3, 2024 Abstract: This paper presents a comparative study of machine learning approaches for automatic document classification. We evaluate Naive Bayes, SVM, Random Forest, and deep learning models on a corpus of 50,000 business documents across 10 categories. Results show that an ensemble approach combining TF-IDF features with fine-tuned BERT embeddings achieves the highest F1-score of 94.2%. The study also introduces a novel preprocessing pipeline for handling OCR artifacts in scanned documents.",
    ]
    for t in generals:
        data.append((t, 'General Document'))
    gen_templates = [
        "Document: {title}. This document contains information about {topic}. Section 1: {section1}. Section 2: {section2}. Additional details and supplementary information are provided in the appendix.",
        "NOTICE: {title}. All concerned parties are informed that {topic}. Details: {section1}. For further information, {section2}. This notice is effective immediately.",
        "MEMORANDUM To: All Staff From: Management Date: {date} Re: {title} {topic}. {section1}. {section2}. Please direct questions to the relevant department.",
    ]
    gen_topics = ["office renovation schedule", "software update procedure", "safety drill instructions",
                  "parking allocation changes", "cafeteria menu updates", "visitor registration process",
                  "equipment maintenance log", "quality checklist review", "inventory reconciliation",
                  "emergency contact list updates"]
    for i in range(42):
        t = gen_templates[i % len(gen_templates)].format(
            title=f"DOC-{9000+i}", date=f"2024-{(i%12)+1:02d}-{(i%28)+1:02d}",
            topic=gen_topics[i % len(gen_topics)],
            section1="Relevant background information and context for stakeholders",
            section2="Action items and deadlines have been communicated to team leads"
        )
        data.append((t, 'General Document'))

    texts = [d[0] for d in data]
    labels = [d[1] for d in data]
    return texts, labels


# ======================================================================
# Main training routine
# ======================================================================

def main():
    print("=" * 60)
    print("  DocuMind AI — Document Classifier Training")
    print("=" * 60)

    texts, labels = build_dataset()
    print(f"\nDataset size: {len(texts)} samples")
    from collections import Counter
    dist = Counter(labels)
    for cat in sorted(dist):
        print(f"  {cat}: {dist[cat]}")

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"\nTrain: {len(X_train)}  |  Test: {len(X_test)}")

    # TF-IDF vectorization
    print("\nFitting TF-IDF vectorizer ...")
    vectorizer = TfidfVectorizer(
        max_features=5000, ngram_range=(1, 2), sublinear_tf=True,
        stop_words='english',
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print(f"  Vocabulary size: {len(vectorizer.vocabulary_)}")

    # Train classifier
    print("\nTraining CalibratedClassifierCV(LinearSVC) ...")
    base = LinearSVC(max_iter=10000, C=1.0, random_state=42)
    clf = CalibratedClassifierCV(base, cv=3)
    clf.fit(X_train_tfidf, y_train)

    # Evaluate
    y_pred = clf.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=clf.classes_)

    print(f"\nAccuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(report)
    print("Confusion Matrix:")
    print(cm)

    # Save model
    os.makedirs(Config.MODEL_PATH, exist_ok=True)
    vec_path = os.path.join(Config.MODEL_PATH, 'tfidf_vectorizer.joblib')
    clf_path = os.path.join(Config.MODEL_PATH, 'document_classifier.joblib')
    joblib.dump(vectorizer, vec_path)
    joblib.dump(clf, clf_path)
    print(f"\nModel saved to {Config.MODEL_PATH}")

    # Save evaluation results
    eval_results = {
        'accuracy': float(acc),
        'classification_report': classification_report(y_test, y_pred, output_dict=True),
        'confusion_matrix': cm.tolist(),
        'classes': list(clf.classes_),
        'train_size': len(X_train),
        'test_size': len(X_test),
        'dataset_distribution': dict(dist),
    }
    eval_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'evaluation_results.json')
    with open(eval_path, 'w') as f:
        json.dump(eval_results, f, indent=2)
    print(f"Evaluation results saved to {eval_path}")
    print("\n✓ Training complete.")


if __name__ == '__main__':
    main()
